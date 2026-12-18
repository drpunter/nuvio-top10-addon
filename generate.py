#!/usr/bin/env python3
"""Build static, ranked Nuvio catalogs from the configured BetterPosters catalog.
Rank order is authoritative: the upstream rows are never re-sorted or filtered.
TMDB is optional enrichment, including JustWatch US provider availability.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import functools
import hashlib
import html
import io
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dist"
W, H = 1280, 720
RELEASE = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
USER_AGENT = "NuvioRankedArtwork/2.0"
CATALOGS = (
    ("movie", "tmdb-today", "top10-movies-us", "Top Movies of the Day"),
    ("series", "tmdb-today-shows", "top10-series-us", "Top Shows of the Day"),
)
RANK_FONT = ROOT / "fonts/ArchivoBlack-Regular.ttf"
FALLBACK_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
TEXT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

def env(name, default=""):
    return os.getenv(name, "").strip() or default

def integer(name, default, lo, hi):
    try:
        return max(lo, min(hi, int(env(name, str(default)))))
    except ValueError:
        return default

def number(name, default, lo, hi):
    try:
        n = float(env(name, str(default)))
        return max(lo, min(hi, n)) if math.isfinite(n) else default
    except ValueError:
        return default

def flag(name, default=True):
    return env(name, "true" if default else "false").lower() in ("1", "true", "yes", "on")

def options():
    return {
        "count": integer("TOP_N", 25, 1, 25),
        "region": env("REGION", "US").upper(),
        "overlap": number("NUMBER_OVERLAP", .40, .18, .60),
        "provider_limit": integer("MAX_PROVIDER_LOGOS", 1, 0, 1),
        "show_provider": flag("SHOW_PROVIDER_LOGOS"),
        "show_rating": flag("SHOW_RATING"),
        "show_genre": flag("SHOW_GENRE"),
        "show_year": flag("SHOW_YEAR"),
        "show_certification": flag("SHOW_AGE_RATING"),
        "art_mode": env("ART_MODE", "auto").lower(),
        "wide_pattern": env("BETTERPOSTERS_WIDE_PATTERN"),
        "workers": integer("WORKERS", 6, 1, 12),
    }

def request(url, max_bytes=24 * 1024 * 1024, attempts=2):
    if not isinstance(url, str) or urllib.parse.urlsplit(url).scheme not in ("https", "http"):
        raise ValueError("Invalid remote URL")
    # Never log the URL: configured manifests and API calls can contain secrets.
    error = "request failed"
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=18) as res:
                data = res.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError("Response exceeds size limit")
                return data
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}"
            if e.code not in (408, 429, 500, 502, 503, 504):
                break
        except Exception as e:
            error = type(e).__name__
        if attempt + 1 < attempts:
            time.sleep(.7 * (attempt + 1))
    raise RuntimeError(error)

def json_request(url):
    return json.loads(request(url, 8 * 1024 * 1024))

def image_request(url, mode="RGBA"):
    if not url:
        return None
    try:
        with Image.open(io.BytesIO(request(url))) as img:
            if img.width * img.height > 40_000_000:
                return None
            return ImageOps.exif_transpose(img).convert(mode)
    except Exception:
        return None

def wide_image(url):
    img = image_request(url)
    return img if img is not None and img.width >= 350 and img.width / img.height >= 1.40 else None

def url_from_manifest(manifest_url, path):
    u = urllib.parse.urlsplit(manifest_url)
    if u.scheme != "https" or u.hostname != "btttr.cc" or not u.path.endswith("/manifest.json"):
        raise ValueError("BETTERPOSTERS_MANIFEST_URL must be an HTTPS btttr.cc manifest URL")
    root = u.path[:-len("/manifest.json")]
    return urllib.parse.urlunsplit((u.scheme, u.netloc, root + "/" + path.lstrip("/"), u.query, ""))

def source_rows(manifest_url, count):
    manifest = json_request(manifest_url)
    declared = {(c.get("type"), c.get("id")) for c in manifest.get("catalogs", [])}
    result = {}
    for kind, source_id, _, _ in CATALOGS:
        if (kind, source_id) not in declared:
            raise RuntimeError(f"BetterPosters manifest is missing {kind}/{source_id}")
        items = []
        seen_pages = set()
        while len(items) < count:
            page_path = f"catalog/{kind}/{source_id}"
            if items:
                page_path += f"/skip={len(items)}"
            page = json_request(url_from_manifest(manifest_url, page_path + ".json"))
            batch = page.get("metas")
            if not isinstance(batch, list) or not batch:
                break
            sig = tuple(str(x.get("id")) if isinstance(x, dict) else "" for x in batch)
            if sig in seen_pages:
                break
            seen_pages.add(sig)
            items.extend(batch)
        selected = items[:count]
        if not selected:
            raise RuntimeError(f"BetterPosters returned no {kind} titles; keeping previous deployment")
        if len(selected) < count:
            print(f"::warning::BetterPosters returned {len(selected)} of {count} requested {kind} titles; publishing available titles in original order")
        for rank, item in enumerate(selected, 1):
            if not isinstance(item, dict) or not item.get("id") or not item.get("name"):
                raise RuntimeError(f"Invalid {kind} at rank {rank}; refusing to change the upstream order")
        result[kind] = selected
    return result

def tmdb(path, **params):
    key = env("TMDB_API_KEY")
    if not key:
        return {}
    q = urllib.parse.urlencode({"api_key": key, "language": "en-US", **params})
    try:
        return json_request("https://api.themoviedb.org/3/" + path + "?" + q)
    except Exception:
        return {}

def numeric_tmdb(item, kind):
    for v in (item.get("tmdb_id"), item.get("tmdbId"), item.get("moviedb_id"), item.get("tmdb"), item.get("id")):
        s = str(v or "")
        m = re.fullmatch(r"(?:tmdb:)?(\d+)", s)
        if m:
            return m.group(1)
        m = re.fullmatch(r"tmdb:(?:movie|tv|series):(\d+)", s)
        if m:
            return m.group(1)
    for v in (item.get("imdb_id"), item.get("imdbId"), item.get("id")):
        if re.fullmatch(r"tt\d+", str(v or "")):
            info = tmdb("find/" + str(v), external_source="imdb_id")
            hits = info.get("movie_results" if kind == "movie" else "tv_results") or []
            if hits:
                return str(hits[0].get("id") or "") or None
    return None

def image_path(path, size="w1280"):
    if isinstance(path, str) and path.startswith("/") and not path.startswith("//"):
        return "https://image.tmdb.org/t/p/" + size + path
    return None

def first_good(urls, wide=False):
    for url in urls:
        im = wide_image(url) if wide else image_request(url)
        if im is not None:
            return im
    return None

def font(size, bold=True):
    files = [str(RANK_FONT), FALLBACK_FONT] if bold else [TEXT_FONT, FALLBACK_FONT]
    for file in files:
        try:
            return ImageFont.truetype(file, max(10, int(size)))
        except OSError:
            continue
    return ImageFont.load_default(size=max(10, int(size)))

def fit_font(text, max_width, max_height, start=84, bold=True):
    size = int(start)
    while size > 10:
        f = font(size, bold)
        a, b, c, d = f.getbbox(text)
        if c - a <= max_width and d - b <= max_height:
            return f
        size = max(10, int(size * .93))
    return font(10, bold)

def fit_text(draw, text, box, color, bold=True, size=54, align="left"):
    x, y, w, h = box
    f = fit_font(text, w, h, size, bold)
    a, b, c, d = f.getbbox(text)
    gx = x if align == "left" else x + (w - (c-a))
    draw.text((gx - a, y + (h - (d-b)) // 2 - b), text, font=f, fill=color)

def rgba_cover(img, size):
    return ImageOps.fit(img.convert("RGBA"), size, Image.Resampling.LANCZOS)

def rounded_layer(img, radius):
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width-1, img.height-1), radius=radius, fill=255)
    out = img.convert("RGBA")
    out.putalpha(mask)
    return out

def gradient_bottom(size, height_fraction=.49, strength=235):
    w, h = size
    start = int(h * (1-height_fraction))
    line = Image.new("L", (1,h))
    line.putdata([int(strength * max(0, (i-start)/max(1,h-start-1))**1.3) for i in range(h)])
    layer = Image.new("RGBA", size, (0,0,0,0))
    layer.putalpha(line.resize(size))
    return layer

def placeholder(title):
    img = Image.new("RGBA", (W,H), (31,38,52,255))
    d = ImageDraw.Draw(img)
    fit_text(d,title[:100],(68,200,W-136,240),(232,238,248,255),size=76)
    return img

def dedupe_providers(raw, region, limit):
    group = (raw.get("results") or {}).get(region) or {}
    chosen, seen = [], set()
    for bucket in ("flatrate","free","ads"):
        for p in sorted(group.get(bucket) or [], key=lambda x: (x.get("display_priority") if isinstance(x.get("display_priority"), int) else 999)):
            name = str(p.get("provider_name") or "").strip()
            canonical = re.sub(r"\s+(?:Standard with Ads|Premium Plus|with Ads|Amazon Channel|Apple TV Channel|Roku Premium Channel|Premium|Essential)$","",name,flags=re.I)
            if not canonical or canonical.casefold() in seen:
                continue
            seen.add(canonical.casefold())
            chosen.append({"name": name, "logo_path": p.get("logo_path"), "bucket":bucket})
            if len(chosen) >= limit:
                return chosen
    return chosen

@functools.lru_cache(maxsize=80)
def provider_icon(path):
    return image_request(image_path(path, "w300"))

def certification_for(detail, kind, region):
    if kind == "series":
        for entry in (detail.get("content_ratings") or {}).get("results",[]):
            if entry.get("iso_3166_1") == region:
                return str(entry.get("rating") or "").strip()
    else:
        for entry in (detail.get("release_dates") or {}).get("results",[]):
            if entry.get("iso_3166_1") == region:
                for date in entry.get("release_dates") or []:
                    cert = str(date.get("certification") or "").strip()
                    if cert:
                        return cert
    return ""

def title_fields(item, detail):
    title = str(item.get("name") or detail.get("title") or detail.get("name") or "Untitled")
    yr = re.search(r"\d{4}",str(item.get("releaseInfo") or item.get("year") or detail.get("release_date") or detail.get("first_air_date") or ""))
    genre = item.get("genres") or [g.get("name") for g in detail.get("genres") or []]
    if isinstance(genre,str):
        genre = [genre]
    imdb = item.get("imdbRating")
    rating, rating_label = "", ""
    for val, label in ((imdb,"IMDb"), (detail.get("vote_average"),"TMDB")):
        try:
            n = float(val)
            if 0 < n <= 10:
                rating, rating_label = f"{n:.1f}", label
                break
        except (TypeError,ValueError):
            pass
    return title, yr.group() if yr else "", [str(x) for x in genre if x], rating, rating_label

def resolve_pattern(pattern, item, tid, kind):
    if not pattern:
        return None
    ident = str(item.get("id") or "")
    imdb = next((str(x) for x in [item.get("imdb_id"),item.get("imdbId"),ident] if re.fullmatch(r"tt\d+",str(x or ""))),"")
    params = {"{imdb_id}":imdb,"{imdb_id?}":imdb,"{tmdb_id}":str(tid or ""),"{tmdb_id?}":str(tid or ""),"{id}":ident,"{type}":kind,"{shape}":"landscape"}
    for key,value in params.items():
        pattern=pattern.replace(key,urllib.parse.quote(value,safe=":"))
    return pattern if "{" not in pattern and pattern.startswith("https://") else None

def render_card(rank, art, clean, title, logo, provider_images, fields, cert, opt, styled=False):
    # True alpha outside the rank and image. No backdrop, tint or outer shadow.
    canvas = Image.new("RGBA",(W,H),(0,0,0,0))
    panel_w = 960
    panel_h = panel_w * 9 // 16
    px = W-panel_w-18
    py = (H-panel_h)//2
    panel = rgba_cover(art,(panel_w,panel_h))
    if not styled:
        panel.alpha_composite(gradient_bottom(panel.size,height_fraction=.31,strength=204))
        d=ImageDraw.Draw(panel)
        title_,year,genres,rating,label=fields
        details=[]
        if opt["show_genre"] and genres:
            details.append(genres[0])
        if opt["show_year"] and year:
            details.append(year)
        if opt["show_rating"] and rating:
            try:
                # Match the requested number-only 0–100 treatment, not an IMDb badge.
                details.append(str(round(float(rating)*10)))
            except (TypeError,ValueError):
                pass
        margin=28
        bottom=panel_h-margin
        right_w=int(panel_w*.46)
        left_w=panel_w-2*margin-right_w-22 if details else int(panel_w*.67)
        if logo is not None and logo.getbbox():
            lg=logo.copy().convert("RGBA")
            lg=lg.crop(lg.getbbox())
            lg.thumbnail((left_w,int(panel_h*.25)),Image.Resampling.LANCZOS)
            panel.alpha_composite(lg,(margin,bottom-lg.height))
        else:
            f=fit_font(title[:100],left_w,int(panel_h*.20),start=62)
            l,t,r,b=f.getbbox(title[:100])
            d.text((margin-l,bottom-b),title[:100],font=f,fill=(250,250,252,255))
        if details:
            fit_text(d,"  ·  ".join(details),(panel_w-margin-right_w,bottom-32,right_w,32),
                     (239,241,245,255),size=27,align="right")

    # Limit overlap for two digits so 10–25 remain legible. Draw a tall
    # numeral to a separate layer and condense its width if necessary.
    text=str(rank)
    fraction=opt["overlap"] if len(text)==1 else min(opt["overlap"],.12)
    available=max(80,px-25)
    max_width=int(available/(1-fraction))
    max_height=int(panel_h*(.91 if len(text)==1 else .67))
    face=fit_font(text,4096,max_height,start=int(panel_h*1.55))
    l,t,r,b=face.getbbox(text)
    tw,th=r-l,b-t
    stroke=max(4,int(th*.027))
    stamp=Image.new("RGBA",(tw+2*stroke+4,th+2*stroke+4),(0,0,0,0))
    ImageDraw.Draw(stamp).text((stroke+2-l,stroke+2-t),text,font=face,fill=(0,0,0,0),
        stroke_width=stroke,stroke_fill=(218,225,234,255))
    if stamp.width>max_width:
        stamp=stamp.resize((max_width,stamp.height),Image.Resampling.LANCZOS)
    hidden=round(stamp.width*fraction)
    nx=px-(stamp.width-hidden)
    ny=(H-stamp.height)//2
    canvas.alpha_composite(stamp,(nx,ny))
    if opt["show_provider"] and provider_images and opt["provider_limit"]:
        # A single free-floating mark, never a square or background tile.
        mark=provider_images[0]
        if mark.mode!="RGBA" or mark.getchannel("A").getextrema()[0]>=50:
            mark=symbol_only(mark)
        if mark is not None:
            mark=ImageOps.contain(mark,(145,100),Image.Resampling.LANCZOS)
            panel.alpha_composite(mark,(panel_w-24-mark.width,24))

    panel=rounded_layer(panel,17)
    pd=ImageDraw.Draw(panel)
    pd.rounded_rectangle((1,1,panel_w-2,panel_h-2),radius=17,outline=(255,255,255,42),width=2)
    canvas.alpha_composite(panel,(px,py))
    return canvas

def safe_name(item):
    return hashlib.sha256(str(item["id"]).encode()).hexdigest()[:12]

def provider_images_for(providers):
    return [img for p in providers if (img:=provider_icon(p.get("logo_path"))) is not None]

def primary_brand(kind, detail, providers):
    """Original TV network when TMDB identifies a single network.
    The networks array is not guaranteed to be chronological. For genuinely
    ambiguous series, omit the logo rather than mislabel a current distributor
    as the originating broadcaster. Movies lack an equivalent network field;
    use the highest-priority subscription/free/ad-supported regional provider.
    """
    if kind != "series":
        return providers[0] if providers else None
    unique = {}
    for network in detail.get("networks") or []:
        if not isinstance(network, dict):
            continue
        name = str(network.get("name") or "").strip()
        if not name:
            continue
        canonical = re.sub(r"[^a-z0-9]+", "", name.casefold())
        # Apple TV and Apple TV+ are the same service in this context.
        if canonical in ("appletv", "appletvplus"):
            canonical = "appletv"
        previous = unique.get(canonical)
        if previous is None or (not previous.get("logo_path") and network.get("logo_path")):
            unique[canonical] = network
    if len(unique) != 1:
        return None
    network = next(iter(unique.values()))
    if not network.get("logo_path") and network.get("id"):
        info = tmdb(f"network/{network['id']}")
        network = {**network, **(info or {})}
    return network

def brand_key(name):
    name=re.sub(r"\s+(?:Standard with Ads|Premium Plus|with Ads|Amazon Channel|Apple TV Channel|Roku Premium Channel|Premium|Essential)$","",str(name or ""),flags=re.I)
    key=re.sub(r"[^a-z0-9]+","",name.casefold())
    return "appletv" if key in ("appletv","appletvplus") else key

@functools.lru_cache(maxsize=8)
def streaming_symbols(region):
    # Look up official provider artwork by the identified brand, not by current
    # availability of a particular series. This preserves its original network.
    raw=tmdb("watch/providers/tv",watch_region=region)
    return raw.get("results") or []

def symbol_only(image):
    """Trim transparent marks; remove a confidently identified flat tile.
    If an opaque background cannot be separated reliably, do not show a square.
    """
    if image is None:
        return None
    im=image.convert("RGBA").copy()
    if not im.getbbox():
        return None
    im=im.crop(im.getbbox())
    im.thumbnail((500,500),Image.Resampling.LANCZOS)
    w,h=im.size
    px=im.load()
    # Samples just inside the four sides catch flat or rounded-square tiles.
    xs=[min(w-1,max(0,round((w-1)*v))) for v in (.20,.35,.50,.65,.80)]
    ys=[min(h-1,max(0,round((h-1)*v))) for v in (.20,.35,.50,.65,.80)]
    ix=max(0,min(w-1,round(w*.045))); iy=max(0,min(h-1,round(h*.045)))
    samples=[px[x,y] for x in xs for y in (iy,h-1-iy)]+[px[x,y] for y in ys for x in (ix,w-1-ix)]
    def distance(a,b): return max(abs(a[i]-b[i]) for i in range(3))
    opaque=[x for x in samples if x[3]>225]
    # Infer a background only when the edges predominantly have the same
    # opaque color. Wide wordmarks with alpha are left alone.
    candidate=max(opaque,key=lambda a:sum(distance(a,b)<18 for b in opaque),default=None)
    alpha=im.getchannel("A")
    had_alpha=alpha.getextrema()[0]<50
    if candidate and (not had_alpha or .75<=w/h<=1.33) and sum(distance(x,candidate)<18 and x[3]>225 for x in samples)>=len(samples)*.75:
        pixels=(im.get_flattened_data() if hasattr(im,"get_flattened_data") else list(im.getdata()))
        new=[]
        for value in pixels:
            delta=distance(value,candidate)
            factor=max(0,min(1,(delta-15)/24))
            new.append((*value[:3],round(value[3]*factor)))
        removed=sum(x[3]>225 and y[3]<50 for x,y in zip(pixels,new))
        kept=sum(y[3]>100 for y in new)
        if removed>=len(pixels)*.25 and kept>=len(pixels)*.008:
            im.putdata(new)
            return im.crop(im.getbbox()) if im.getbbox() else None
    if had_alpha:
        return im
    # Non-square or complex opaque marks are not reliable cutouts.
    return None

def primary_brand_images(kind, detail, providers, opt):
    if not opt["show_provider"] or opt["provider_limit"] < 1:
        return []
    choice=primary_brand(kind,detail,providers)
    if choice is None:
        return []
    key=brand_key(choice.get("name") or choice.get("provider_name"))
    # Netflix and Apple TV use watch-provider app symbols rather than the
    # network text wordmark. Match all candidates to the already selected brand.
    paths=[]
    if key in ("netflix","appletv"):
        matches=[p for p in [*providers,*streaming_symbols(opt["region"])]
                 if brand_key(p.get("name") or p.get("provider_name"))==key]
        matches.sort(key=lambda p: len(str(p.get("name") or p.get("provider_name") or "")))
        paths.extend(p.get("logo_path") for p in matches)
    paths.append(choice.get("logo_path"))
    seen=set()
    for path in paths:
        if not path or path in seen:
            continue
        seen.add(path)
        mark=symbol_only(provider_icon(path))
        if mark is not None:
            return [mark]
    return []

def select_artwork(item,detail,tid,kind,opt):
    # Prefer the actual backdrop URLs supplied by BetterPosters, including
    # its provider-selected image. Compose labels only on unstyled artwork.
    source_clean=first_good([item.get("background"),item.get("backdrop"),
                            item.get("backdropUrl"),item.get("fanart")],wide=True)
    clean=source_clean
    if clean is None:
        clean=wide_image(image_path(detail.get("backdrop_path")))
    if opt["art_mode"] not in ("backdrop","layout"):
        preferred=resolve_pattern(opt["wide_pattern"],item,tid,kind)
        for candidate in (preferred,item.get("landscapePoster"),item.get("landscape_poster"),item.get("poster")):
            art=wide_image(candidate)
            if art is not None:
                # A known pre-rendered BetterPosters image must be left intact.
                host=urllib.parse.urlsplit(candidate).hostname or ""
                styled=bool(candidate==preferred or host=="btttr.cc" or host.endswith(".btttr.cc"))
                return art,clean,styled,"BetterPosters finished landscape" if styled else "BetterPosters catalog wide artwork"
    if clean is not None:
        return clean,clean,False,"BetterPosters catalog backdrop" if source_clean is not None else "TMDB fallback backdrop"
    if opt["art_mode"] in ("backdrop","layout"):
        for candidate in (item.get("landscapePoster"),item.get("landscape_poster"),item.get("poster")):
            if not isinstance(candidate,str):
                continue
            host=urllib.parse.urlsplit(candidate).hostname or ""
            if host=="btttr.cc" or host.endswith(".btttr.cc"):
                continue # A finished image may have its own inseparable descriptors.
            art=wide_image(candidate)
            if art is not None:
                return art,art,False,"BetterPosters catalog wide fallback"
    # Avoid cropping a finished portrait into a landscape frame. Preserve the
    # ranked title with a neutral fallback when no genuine wide image exists.
    return placeholder(str(item.get("name") or "Untitled")),None,False,"placeholder (no wide image)"

def build_item(kind, item, rank, cat, opt, site):
    tid=numeric_tmdb(item,kind)
    tmdb_kind="movie" if kind=="movie" else "tv"
    detail=tmdb(f"{tmdb_kind}/{tid}",append_to_response=("release_dates" if kind=="movie" else "content_ratings")) if tid else {}
    title,year,genres,rating,rating_label=title_fields(item,detail)
    raw=tmdb(f"{tmdb_kind}/{tid}/watch/providers") if tid else {}
    providers=dedupe_providers(raw,opt["region"],10)
    icons=primary_brand_images(kind,detail,providers,opt)
    cert=certification_for(detail,kind,opt["region"])
    art,clean,styled,art_source=select_artwork(item,detail,tid,kind,opt)
    logo=image_request(item.get("logo"))
    if logo is None and tid:
        logos=tmdb(f"{tmdb_kind}/{tid}/images",include_image_language="en,null").get("logos") or []
        if logos:
            logo=image_request(image_path(logos[0].get("file_path"),"w500"))
    card=render_card(rank,art,clean,title,logo,icons,(title,year,genres,rating,rating_label),cert,opt,styled)
    # Include build ID in filenames: clients must not keep yesterday's image.
    stem=f"{cat}-{rank:02}-{safe_name(item)}-{RELEASE}"
    wide_file=stem+"-wide.png"
    card.save(OUT/"img"/wide_file,"PNG",optimize=True)
    bg_file=stem+"-bg.jpg"
    rgba_cover(clean if clean is not None else art,(1920,1080)).convert("RGB").save(OUT/"img"/bg_file,"JPEG",quality=86,optimize=True)
    meta={"id":item["id"],"type":kind,"name":title,
          "poster":f"{site}/img/{wide_file}","posterShape":"landscape",
          "landscapePoster":f"{site}/img/{wide_file}","background":f"{site}/img/{bg_file}"}
    description=str(item.get("description") or detail.get("overview") or "")
    if providers:
        availability=", ".join(p["name"] for p in providers[:5])
        description=(f"Available in {opt['region']} on {availability}. " + description).strip()
    meta["description"]=description
    if item.get("releaseInfo") or year:
        meta["releaseInfo"]=str(item.get("releaseInfo") or year)
    if genres:
        meta["genres"]=genres
    for field in ("imdbRating","runtime","released","cast","director","writer","country","language","status"):
        if item.get(field) is not None:
            meta[field]=item[field]
    if cert:
        meta["app_extras"]={"certification":cert}
    if logo is not None and logo.getbbox():
        logo=logo.crop(logo.getbbox())
        logo.thumbnail((800,400),Image.Resampling.LANCZOS)
        logo_file=stem+"-logo.png"
        logo.save(OUT/"img"/logo_file,"PNG")
        meta["logo"]=f"{site}/img/{logo_file}"
    # Do not publish private source artwork URLs or the configured manifest.
    return meta,art_source,len(icons)

def public_site():
    site=env("SITE_URL").rstrip("/")
    u=urllib.parse.urlsplit(site)
    if u.scheme!="https" or not u.netloc or u.username or u.password or u.query or u.fragment:
        raise RuntimeError("SITE_URL must be the public HTTPS GitHub Pages base URL")
    return site

def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),"utf-8")

def main():
    opt=options()
    manifest=env("BETTERPOSTERS_MANIFEST_URL")
    if not manifest:
        raise RuntimeError("Missing BETTERPOSTERS_MANIFEST_URL repository secret")
    site=public_site()
    source=source_rows(manifest,opt["count"])
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT/"img").mkdir(parents=True)
    catalogs=[]
    sections=[]
    for kind, source_id, catalog_id, title in CATALOGS:
        print(f"{title}: rendering {len(source[kind])} titles in exact BetterPosters order")
        with concurrent.futures.ThreadPoolExecutor(max_workers=opt["workers"]) as pool:
            tasks=[pool.submit(build_item,kind,it,rank,catalog_id,opt,site) for rank,it in enumerate(source[kind],1)]
            results=[f.result() for f in tasks]
        metas=[r[0] for r in results]
        assert [m["id"] for m in metas] == [it["id"] for it in source[kind]]
        write_json(OUT/"catalog"/kind/(catalog_id+".json"),{"metas":metas})
        catalogs.append({"type":kind,"id":catalog_id,"name":title,"showInHome":True,"pageSize":opt["count"]})
        cards=[]
        for i,(m,art_source,icons) in enumerate(results,1):
            print(f"  #{i:02d} {m['name']} | artwork={art_source} | {icons} provider logos")
            cards.append(f'<li><img loading="lazy" src="{html.escape(m["poster"],quote=True)}" alt=""><span>{i}. {html.escape(m["name"])}</span></li>')
        sections.append("<section><h2>"+html.escape(title)+"</h2><ol>"+"".join(cards)+"</ol></section>")
    badge=Image.new("RGBA",(256,256),(18,22,30,255)); d=ImageDraw.Draw(badge)
    fit_text(d,"TOP",(15,16,226,70),(232,237,244,255),size=62)
    fit_text(d,str(opt["count"]),(15,86,226,150),(232,237,244,255),size=140)
    badge.save(OUT/"logo.png")
    now=dt.datetime.now(dt.timezone.utc)
    write_json(OUT/"manifest.json",{
      "id":"community.top10today","version":f"2.{now.strftime('%Y%m%d')}.{now.strftime('%H%M%S')}",
      "name":"Ranked Daily Catalogs",
      "description":f"Up to {opt['count']} titles per BetterPosters row in original order. TV badges identify the network when unambiguous; movie badges represent one {opt['region']} availability provider, not regional audience rankings. This product uses the TMDB API but is not endorsed or certified by TMDB. Provider availability by JustWatch.",
      "logo":site+"/logo.png","resources":["catalog"],"types":["movie","series"],"idPrefixes":["tt","tmdb:"],
      "catalogs":catalogs,"behaviorHints":{"configurable":False,"configurationRequired":False}
    })
    (OUT/".nojekyll").touch()
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Ranked Daily Catalogs</title>
<style>body{background:#121722;color:#e9edf5;font:16px system-ui;margin:auto;max-width:1200px;padding:24px}a{color:#9dd7ff}h2{margin-top:40px}ol{list-style:none;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}li{border-radius:10px;overflow:hidden;background:#202635}li img{width:100%;display:block}li span{display:block;padding:10px}p{color:#aab5c5}</style><h1>Ranked Daily Catalogs</h1>'''
    page+=f'<p><a href="{html.escape(site+"/manifest.json",quote=True)}">Manifest URL</a> · Generated {html.escape(now.isoformat())}</p>'
    page+="".join(sections)
    page+='<p>Ranking order and source catalogs: BetterPosters. Data and artwork enrichment: TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB. TV network information: TMDB. Movie streaming availability information: JustWatch.</p></html>'
    (OUT/"index.html").write_text(page,"utf-8")
    print("Success: both catalogs retain the source rank and have landscape artwork.")
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        # Error text from our own validation is safe; remote URLs are never printed.
        print("Build failed:",type(e).__name__,str(e) if isinstance(e,(RuntimeError,ValueError)) else "",file=sys.stderr)
        raise SystemExit(1)

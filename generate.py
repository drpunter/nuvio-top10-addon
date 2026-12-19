#!/usr/bin/env python3
"""Build static, ranked Nuvio catalogs from the configured BetterPosters catalog.
Rank order is authoritative: the upstream rows are never re-sorted or filtered.
TMDB is optional enrichment, including JustWatch US provider availability.
"""
from __future__ import annotations

import base64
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
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "dist"
W, H = 1280, 720
PANEL_H = 680
PANEL_W = round(PANEL_H * 2 / 3)
# A fixed poster position, centered next to the numeral with transparent side margins.
PANEL_X = 640
PANEL_Y = (H - PANEL_H) // 2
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
        "count": integer("TOP_N", 10, 1, 10),
        "region": env("REGION", "US").upper(),
        "overlap": number("NUMBER_OVERLAP", .25, .08, .60),
        "provider_limit": integer("MAX_PROVIDER_LOGOS", 1, 0, 1),
        "show_provider": flag("SHOW_PROVIDER_LOGOS"),
        "show_rating": flag("SHOW_RATING"),
        "show_genre": flag("SHOW_GENRE"),
        "show_year": flag("SHOW_YEAR"),
        "show_certification": flag("SHOW_AGE_RATING"),
        "art_mode": env("ART_MODE", "portrait").lower(),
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

# High-resolution outline masks rendered from the user-supplied Netflix Sans Bold OTF.
# Only the ten requested rank images are included, not the font file.
# Supersampled monochrome masks are anti-aliased at display size.
# Rank 10 is rendered as a pair, preserving the original font's spacing.
RANK_OUTLINE_MASKS = {
    "1": (
        "iVBORw0KGgoAAAANSUhEUgAAA0sAAAcfAQAAAADbb1UpAAAJv0lEQVR42u3dPW5b1xbF8U3SAFM8SBoAoWgYKgREQ8kQVKp4hUqXGsIbih7gwm"
        "VGEBCCilfSQQo5kH1fIUU8l7wf52OvjST4q7FUCD8vmneftU9hmv3Dvn7qoqRF122DqB+77jksVPfdbBlAnZvZIixU1z1EpDoxM7OLiFRd13Vd"
        "twtIdfr6xw9hobpnfaq3UPZB/yb8cyR1S3Wq9f5bNXX7/nSpX8D1fvYtVlrq39d7SvsCru8s6t/qMv1B+gKufk2nrjTVVe8nJbV6CKP6oZTUQS"
        "gltbEoarENo86T77/dmV0sQ0J9kqbqhbqWUkehZNTpUSgZtUu+f5K+A9NQ3YWUSkM9Sp+roVAi6mYglIZKz/n3UBrqNvn+N+kM7JWXMymVhvoi"
        "neyr4VAK6mo4lIDqnfP3UioN9VXabnuhPkoP/NFQ7tRiNJQ7dT4aypvqlZfP0nJ2XF5U1HEjk1FToZypqVC+VO+cv5ZSQ+VFQw2WFw01HcqTWk"
        "+H8qRup0M5Ur3yciGlRsqLgBppZApqNpQbtZoN5Ub1znlTUuPlxZ0aLy/eVE4oJ2qTEcqH6p3zY6F8qMPrJB01WV58qcny4kplhvKgTvJCeVDp"
        "Of9kSmqmvHhSM+XFkcoO1U7d5IZqpoavkyTU8HWSgpovL27UfHnxokpCNVKXBaHaqN45fy+lcsqLD5VVXnyoslAt1KIsVAt1XhaqgZq6TnKmMs"
        "uLA5VbXhyo4lD1VHGoamr6OsmVyi4vzVR+eWmmKkJVUuuKUJXUbUWoOmr2OsmPKikvbVRReWmj6kLVUKu6UDVUxnWSE1VYXlqowvLSQFWHKqc2"
        "taGKqbzrJBcq7zrJgyovL9VUeXmppVpCFVInDaEKqV1DqDKqopHVUjXlpY6qaWSV1E1TqBKq4DqplSq4TmqkKstLDVVZXiqo5lD51GVrqGyqd8"
        "6fSanaRlZO1ZeXYqq6kRVTHqEyqY1DqDyq+DqpnmopL2VUU3kpo3xCZVE+oXKoU59QOVRaXp5MSTWWlxKqrZGVUG6h5qkbr1CzVN11UhXVXF6y"
        "qfbykk05hpqhVo6hZqgrx1DTVO+cv5dSHuUlj3IpL3mUb6gpauEbaopquE4qpJzKSw7lVF4yKPdQ49SJd6hxaucdapRqu04qotzKyyzlV15mKU"
        "GoEWotCDVCtV4n5VOe5WWG8iwv05Qm1CB1KQk1RPXO+TMp5XCdlEk5l5cpyrm8TFCyUMfURhXqiPK5Tsqi3MvLKOVfXkYpYahDShjqgDoVhjqg"
        "0nP+yZSUoryMUIryMkxpQ/WoG2molHK8TpqjNOVliBKVlyFKHWpPrdSh9tSVOtQ71Tvn76WUrLwcUbryckQFhHqjFgGh3qjzgFCvlLCRHVLK8t"
        "KnlI3sgDoJCWVLU1wnjVGC66QxSnzOJ1R6egjKS0r9KyiULdNjUBrKlvZzUChb2p20kaXUQn3O76mluLwk1IeoUBYXypbv/7vuV1NTZ+pz/vgF"
        "lJ3ze+oiKtR7Kn2od0ofypavZ+G3O4tK9cmiKGF5Sai7qFCvqUJCvVJPFkVpz/ke9Whh1H/iKIOCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo"
        "KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoqizsOo3ie2aamTuBdw"
        "F0adxr0tbsKo3oeYaqnLsOdq9RBGXYVNi8VDGHVuYdQ2jDq1MGoXRq3jzqvbMKp6JpVTlxZF1c+kYmoTVmMW2zDq3MKobRh1amHUTRjV9vgWUb"
        "cWRa3uwqgri6IaZ1IJtbEoqnUmFVDpmvNRSyWVov6jMbOodCZ90r6AyUxq+AjsHCqdSY/at0VSKVo+RXJZ9vj+pn2zpzPpTEqla84X7SOcVop7"
        "LZXMpLaP612WPL6ftTMwnUnXUmrtMpOyqFuXmZRDOc2kHCpdcy6k1Mrr8Z2nNk4zaZ5KK0X756Ivc2fSRy3lNpNmKb+ZNEvduM2kOSp9fD0+mH"
        "qZN5MupNTKcSbNUFeOM2macp1J09TGq1LMUgvfx3eKcllz8iiXNSeL8llzsiifNSeHWns/vuOU05qTQXmtORmU15ozT7mtOfOU25ozSwlm0hh1"
        "4lsppii/NWeOclxz5ijHNWeGksykYcpzzZmmVprHd4hyXXMmKd81Z5LyXXMmKdFMGqCc15wpynnNmaC815wJynvNGafc15xxyn3NGaWEM+mQ8l"
        "9zxqiF8vHtU4I1Z4wSrDkjlGLNGaGkM6lHaWdSj5KsOYOUZs0ZpDRrzhAlWnOGKNGaM0DJZ9KeUq05A9RO/vj+ScnWnGNKtuZMVs5HC6Muwqgv"
        "FkadSan0if1qYak+hlG6mXREfTYt9RAxkw5TPZmY2qorxUCqR1NTu4iZ1E/1xeTUs7pS7KmXkMfXzGz5PWImvVKdcM05fFvciStFQj0EzKQ3ah"
        "swk96o/wXMpDfqD92ac0h119pKkQ6m/y4sior6goKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKC"
        "goKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo"
        "KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKC"
        "goKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo"
        "KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKC"
        "goKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo"
        "KCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgjIz+1D8Gy9mi65C2vJvBfV3o75XSg//zBdwUf4rXaX0134B76qgroZ6qKK+/8Uf4W0V9FJD"
        "7aqo5xrquYra1VAvVdS2hqobgg8106JuXCyq3uzXFb/zrW7c/lLxO7/XUb8H/fXMzH7qSr9ezOz/XfQo+lXVqQ4AAAAASUVORK5CYII="
    ),
    "2": (
        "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"
        "1Qq0a/dQVEGs0jArxiqJBPh0rEKuAvdGFcMqjQfCE2VVV1SNVemyCt9YOSlWqawCJ8qqrqgaqwQGaP8qDQCAWIVfBXbdScaWKmBWnLEKz6qOqG"
        "JY9ZUId8VKllUKWxgbq0RyNVlWvUrFsErlihWGVeBV4O6oYlhVQdLIWJUrq0SuWDkRVomYFSfCKpVV4HRZ9RLVT8cqDQCAWCVye43rqN3sexZk"
        "VoFdNqx6lvrpWCWzsuIkWFVDzo2xSoFVTwmQMquepGJYJdRYOQFWqawCp8yqp6gaq5JlldStgA7PKqlVYIdnlZRZccaqjXBUMaz6fj0UetI/sI"
        "oQexgjtjAeiyrmngWx22tcNqx6kJo2qx6kYlgldsXKPduMNlmz4uCsaiA/eARWabPqPqqJs+peKoZVclesHJpVcmbFoVlVQX7wiNTEWXUvNXFW"
        "wXtAwWesHJhVgrfXODCrBFeBXTasupOaOqvgPaDGygpoD2ONB8KTZ9UtV5Nn1U1q8qy6ScWwSvJWQIdllZxZMVZ9dlZ95CqGVaK3Ajooq0RXgR"
        "2UVaJmxRmrBEaJ7AGLliCt5Ov4Y3Fbs4KsV83knln4R3XNVQyrSrkE/dvHtAKySmYU7VUqkFVCo7lKxbDqu6DUb9dptd6Qz0vPx3yEoNQ/Fg7J"
        "Kknwl9fDp84qopNzebCKqLhMKwyrvoqW/tYBWVWLSm0ckFWNrKMqMmEV0f+6TFj1cXwIq+ay9wH/w+FYtRCOqsOxqpJVei6sObDqEtUsWHVOUw"
        "irCuEFoD8cjFVOOKhlkQur6N1lwypyubDqLBW037r0KGGs+l9JD3CdCGuNVXGm1NPp4FCs0hkaO7piograv4oUCAB6P6CG1DIPVpG7YHWTxaxa"
        "ps+q67SqMmGVO7v3Yx5SM2EVuXOx+plPVLf5SM2DVZQBqz6cVSa+6iz1mI/UQz5Sf+YjdZuP1E0eUgvKZDgik2pSTapJNakm1aSaVJNqUk2qST"
        "WpJtWkmlSTalJNqkk1qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWkmlSTalJNqkk1qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWk"
        "mlSTalJNqkk1qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWkmlSTalJNqkk1qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWkmlSTal"
        "JNqkk1qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWkmlSTalJNqkk1qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWkmlSTalJNqkk1"
        "qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWkmlSTalJNqkk1qSbVpJpUk2pSTapJNakm1aSaVJNqUk2qSTWpJtWkmlSTalJNquYoiE55KH"
        "23BDCpJhU9DhlFdUZEjcEKO/Z5TauNEQA8do5om09Ud3ko3eaTAJuCaL7Pw646okM+uXrMQuiJXC5dwJEcEbU5SP1FjjIpVztyRPQjC6xSQUSz"
        "HBhQkCOi9wyU/nGxK1X6Uv+H6P8AfljNgMfS1AQAAAAASUVORK5CYII="
    ),
    "3": (
        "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"
        "AAAAAElFTkSuQmCC"
    ),
    "4": (
        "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"
        "KGXB9cvnrWDyJ0Qw4YRehjmr8K+uOaW/4/1fG3n6bpmvmTStLmgDKk+gMm39JzlmqdJGWjp80BZTDkAJXbp+X/U61yrh/yznpJmwOGMfDTR9df"
        "9WteeuJZvyS1Ty9fvKEcek/MegD9I++sl7yzXph16NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHT"
        "p06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp0"
        "6NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06N"
        "ChQ4cOHTp06NChQ4cOHTp06NChQ4cOHXrG27aUMrX4RtPCi/Tp9OIfXBkY6N3Qj1x16PNvl8xX/YOBaX47DyeuevPbaTjnveqXrPKPzU+N7NVD"
        "72a4Jr3oUxluSem3MkxJ6dcylKTR8VKG8s+ky7QM5V856f8sm/KXNmdM5cNxGspQfks57P8pZVNSPg/z393np5A27u6NaXv8eqCbQocOHTp06N"
        "ChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NCh"
        "Q4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4"
        "cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4cO"
        "HTp06NChQ4cOHTp06NChQ4cOHTp06NChQ4euftu2+kabiasOHboy3fYQPXHVu6UfLXf6eNur3uj2y2S4MesrbyeHE5Wr/up2NtznpkG/GO5z1a"
        "BfHX7cRvSbw5A1olvy10mDbkkCH68qYyP6p8Un+zSIXPV/Lb7H/1RC7//q/7Ct6NO49B6HV//g/16D3m/iha+gAAAAAElFTkSuQmCC"
    ),
    "5": (
        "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"
    ),
    "6": (
        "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"
        "lFTkSuQmCC"
    ),
    "7": (
        "iVBORw0KGgoAAAANSUhEUgAABSwAAAb8AQAAAAA2RuL7AAAbi0lEQVR42u2dQZKkynJFAxqzYiCzZqhZsZNmKX8J2kHnUrQUlqAlMNQQmWmQAx"
        "5o8N7/6n5dXUlcd78RDs48Mw+HiOAkRZFNSl/XVPfWpNSmVDtlWlNq0petdsw/utSmf6udMn1JqU1D9Zjpkdr0j/ox/5GadNSP+T9D29RPmfrU"
        "tg4wu9R2DjDb5EFmSqntHUA2Xmx++ff/8KCzHT3InLxMocDUxJw8UI5x0AMzMGXbcRyPugnfj2ONgx6YgRmYgRmYgRmYgRmYgRmYgRmYgRmYgR"
        "mYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmY"
        "gRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgR"
        "mYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmY"
        "gRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgRmYgflyW8Om1jbG2Lwf5hQ2FbdHSkvYVNoaPzN9bn0cbx82HzGFlLYupSOWd62tT2"
        "kPm1rb4GZB2hxgjm5sPmMKKcb76sVm+n5Qt0c24HEcc4zN336xAeLdh036QT/Aw+3C5sPNFJqpH7dj8R4L0m+SDIr31C4+bK7kJIPi3cXY3FJq"
        "n9RPzD92oxubz5TajfqJ6IRt98pVTimtKbUH9UPRc16bX4D0QF1SatN/+jhZrmQ3SLynNv2vg3hPbfrDQbynJqWvvMN+ZJ9Nvmz/OvCk7etx5J"
        "9LvhzHwT1ZDsiL/ox38jkdPjMTMUfkRX/GO9nm04FNyYAmYk6CAc21uXIGtGxtP478Kv52HCvd5lL/FGrQAc23OddvE/ukh2CkQNtfEZE/72aq"
        "zU4yoKlj84AHdOUnSz6epIrjarFmvHNtbg5sSuKda/PpwOYkGdBUmyt3QFOr+Em3ucADmoYpuxBEtTkj8251dLL0UcWRHprxTrWJxzsPs79BvP"
        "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"
        "jgAAAABJRU5ErkJggg=="
    ),
    "8": (
        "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"
        "foY5/j+YGu/twJlygwAAAABJRU5ErkJggg=="
    ),
    "9": (
        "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"
    ),
    "10": (
        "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"
    ),
}

@functools.lru_cache(maxsize=10)
def rank_outline_mask(rank):
    """Decode pre-rendered font-derived grayscale alpha; do not substitute a font."""
    encoded=RANK_OUTLINE_MASKS[str(rank)]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as source:
        return source.convert("L")

def numeral_glyph(rank,height):
    """Render the font's actual outline at the requested height."""
    mask=rank_outline_mask(rank)
    resized=mask.resize((round(mask.width*height/mask.height),height),Image.Resampling.LANCZOS)
    img=Image.new("RGBA",resized.size,(205,213,222,0))
    img.putalpha(resized)
    return img

def rank_layer(rank,opt):
    # Build hollow numerals independently from the artwork, then fade their
    # alpha horizontally so the outline disappears behind the portrait.
    digits=str(rank)
    # A large overlap on a footless 1 would obscure its stem; limit it for 1
    # and 10 but keep the existing configurable overlap on all other ranks.
    fraction=min(opt["overlap"],.12) if rank in (1,10) else opt["overlap"]
    height=round(PANEL_H*.96)
    # Use the entire rank rendered from the provided font, including 10.
    stamp=numeral_glyph(digits,height)
    available=PANEL_X-20
    max_width=round(available/(1-fraction))
    if stamp.width>max_width:
        stamp=stamp.resize((max_width,stamp.height),Image.Resampling.LANCZOS)
    hidden=max(1,round(stamp.width*fraction))
    visible=max(1,stamp.width-hidden)
    # Leave the left side prominent and soften the visible rightmost outline.
    # Behind the opaque poster it fades to zero, fading by alpha, not black fill.
    values=[]
    for x in range(stamp.width):
        if x<=visible:
            position=x/max(1,visible)
            level=round(235-166*position**1.50)
        else:
            level=round(69*max(0,1-(x-visible)/max(1,hidden)))
        values.append(max(0,min(255,level)))
    strip=Image.new("L",(stamp.width,1))
    strip.putdata(values)
    gradient=strip.resize(stamp.size)
    stamp.putalpha(ImageChops.multiply(stamp.getchannel("A"),gradient))
    return stamp,PANEL_X-visible,(H-stamp.height)//2

def render_card(rank,art,clean,title,logo,provider_images,fields,cert,opt,styled=False):
    # Landscape RGBA canvas; the original title artwork remains portrait.
    canvas=Image.new("RGBA",(W,H),(0,0,0,0))
    stamp,nx,ny=rank_layer(rank,opt)
    canvas.alpha_composite(stamp,(nx,ny))
    panel=rgba_cover(art,(PANEL_W,PANEL_H))
    # Native portrait artwork already contains its title. Add lettering only
    # to a last-resort backdrop or neutral fallback, never over a full poster.
    if not styled:
        panel.alpha_composite(gradient_bottom(panel.size,height_fraction=.37,strength=215))
        if logo is not None and logo.getbbox():
            lg=logo.copy().convert("RGBA")
            lg=lg.crop(lg.getbbox())
            lg.thumbnail((PANEL_W-48,round(PANEL_H*.22)),Image.Resampling.LANCZOS)
            panel.alpha_composite(lg,((PANEL_W-lg.width)//2,PANEL_H-55-lg.height))
        else:
            fit_text(ImageDraw.Draw(panel),title[:100],(24,PANEL_H-180,PANEL_W-48,120),
                     (250,250,252,255),size=64)
    if opt["show_provider"] and provider_images and opt["provider_limit"]:
        mark=provider_images[0]
        if mark.mode!="RGBA" or mark.getchannel("A").getextrema()[0]>=50:
            mark=symbol_only(mark)
        if mark is not None:
            mark=ImageOps.contain(mark,(round(PANEL_W*.25),round(PANEL_H*.09)),Image.Resampling.LANCZOS)
            # Single logo without a tile. Top-left matches the reference.
            panel.alpha_composite(mark,(23,23))
    panel=rounded_layer(panel,12)
    canvas.alpha_composite(panel,(PANEL_X,PANEL_Y))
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

def portrait_image(url):
    im=image_request(url)
    return im if im is not None and im.width>=180 and .46<=im.width/im.height<=.81 else None

def select_artwork(item,detail,tid,kind,opt):
    # Use the original BetterPosters portrait exactly as delivered (it may
    # already have customized title art, ratings, genre and other badges).
    clean=first_good([item.get("background"),item.get("backdrop"),
                      item.get("backdropUrl"),item.get("fanart")],wide=True)
    if clean is None:
        clean=wide_image(image_path(detail.get("backdrop_path")))
    source_urls=[item.get("portraitPoster"),item.get("portrait_poster"),item.get("poster")]
    fallback=image_path(detail.get("poster_path"),"w780")
    candidates=[(url,"BetterPosters catalog portrait") for url in source_urls]
    if opt.get("art_mode")=="tmdb":
        candidates=[(fallback,"TMDB portrait")]+candidates
    else:
        candidates.append((fallback,"TMDB fallback portrait"))
    seen=set()
    for url,origin in candidates:
        if not isinstance(url,str) or not url or url in seen:
            continue
        seen.add(url)
        art=portrait_image(url)
        if art is not None:
            return art,clean,True,origin
    if clean is not None:
        return clean,clean,False,"portrait crop of fallback backdrop"
    return Image.new("RGBA",(PANEL_W,PANEL_H),(31,38,52,255)),None,False,"placeholder (no portrait image)"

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
    wide_file=stem+"-landscape.png"
    card.save(OUT/"img"/wide_file,"PNG",optimize=True)
    bg_file=stem+"-bg.jpg"
    rgba_cover(clean if clean is not None else art,(1920,1080)).convert("RGB").save(OUT/"img"/bg_file,"JPEG",quality=86,optimize=True)
    meta={"id":item["id"],"type":kind,"name":title,
          "poster":f"{site}/img/{wide_file}","posterShape":"landscape",
          "landscapePoster":f"{site}/img/{wide_file}",
          "background":f"{site}/img/{bg_file}"}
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
    print("Success: both catalogs retain the source rank and have landscape ranked portrait artwork.")
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        # Error text from our own validation is safe; remote URLs are never printed.
        print("Build failed:",type(e).__name__,str(e) if isinstance(e,(RuntimeError,ValueError)) else "",file=sys.stderr)
        raise SystemExit(1)

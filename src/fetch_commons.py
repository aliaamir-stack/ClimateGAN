"""
Phase 2 — Fetch Wikimedia Commons images
Fetches ~40 dry, daylight, street-level images (Karachi + South Asia priority)
via MediaWiki API (queried via en.wikipedia.org gateway to avoid commons reset).
Records sources in data/SOURCES.csv and builds results/contact_sheet_raw.jpg.

Usage:
    python src/fetch_commons.py
"""

import csv
import os
import re
import sys
import time
from pathlib import Path
from datetime import date
from io import BytesIO

import requests
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_WEB = REPO_ROOT / "data" / "raw_web"
SOURCES_CSV = REPO_ROOT / "data" / "SOURCES.csv"
CONTACT_SHEET = REPO_ROOT / "results" / "contact_sheet_raw.jpg"
RAW_WEB.mkdir(parents=True, exist_ok=True)
(REPO_ROOT / "results").mkdir(parents=True, exist_ok=True)

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": "ClimateGANAcademic/1.0 (academic.project@nu.edu.pk) python-requests"
}
TARGET = 40
RATE_LIMIT = 0.5


def _licence_ok(extmeta):
    """Return (licence_str, ok) from extmetadata dict."""
    for key in ("LicenseShortName", "License", "UsageTerms"):
        raw = extmeta.get(key, {}).get("value", "")
        if raw:
            low = raw.lower()
            if any(x in low for x in ["cc by", "cc0", "public domain", "cc-by", "cc-sa"]):
                return raw, True
    return "", False


def search_commons_images(query, limit=10):
    """Search images via MediaWiki generator=search on File namespace."""
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}",
        "gsrnamespace": 6,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "format": "json",
        "gsrlimit": limit,
    }
    try:
        r = requests.get(API, params=params, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            return []
        pages = r.json().get("query", {}).get("pages", {})
    except Exception as e:
        print(f"  [warn] search query failed: {e}")
        return []

    results = []
    for pid, page in pages.items():
        ii_list = page.get("imageinfo", [])
        if not ii_list:
            continue
        ii = ii_list[0]
        mime = ii.get("mime", "")
        if not mime.startswith("image/"):
            continue
        url = ii.get("url", "")
        if not url:
            continue
        extmeta = ii.get("extmetadata", {})
        licence_str, ok = _licence_ok(extmeta)
        if not ok:
            continue

        author = (
            extmeta.get("Artist", {}).get("value", "")
            or extmeta.get("Credit", {}).get("value", "unknown")
        )
        author = re.sub(r"<[^>]+>", "", author).strip() or "Wikimedia contributor"
        src_url = ii.get("descriptionurl", url)
        raw_title = page.get("title", "").replace("File:", "").strip()
        low_title = raw_title.lower()
        skip_words = [
            "map", "osm", "radar", "umbra", "satellite", "aerial", "night",
            "interior", "museum_@", "memorial", "obelisk", "lake", "river",
            "1900", "ca.", "crest", "logo", "flag", "diagram", "flood",
            "panoramic_view_from_air", "moon", "evening", "sunset", "portrait",
        ]
        if any(w in low_title for w in skip_words) or low_title.endswith(".tif"):
            continue
        safe_name = re.sub(r"[^\w\.\-]", "_", raw_title)

        results.append({
            "filename": safe_name,
            "url": url,
            "src_url": src_url,
            "author": author,
            "licence": licence_str,
        })
    return results


def download_and_resize(info, dest_dir, max_dim=1280):
    """Download image, apply EXIF orientation, resize to max_dim, save as JPEG/PNG."""
    dest = dest_dir / info["filename"]
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    try:
        r = requests.get(info["url"], headers=HEADERS, timeout=25)
        if r.status_code != 200:
            return None
        img = ImageOps.exif_transpose(Image.open(BytesIO(r.content))).convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        # Ensure standard jpg or png extension
        if not dest.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            dest = dest.with_suffix(".jpg")
            info["filename"] = dest.name
        img.save(dest, quality=85)
        time.sleep(RATE_LIMIT)
        return dest
    except Exception as e:
        print(f"  [warn] download/resize failed for {info['filename']}: {e}")
        return None


def append_sources(records):
    """Record provenance in data/SOURCES.csv."""
    fieldnames = [
        "filename", "source", "url", "author", "licence",
        "date_retrieved", "notes",
    ]
    today = date.today().isoformat()
    write_header = not SOURCES_CSV.exists() or SOURCES_CSV.stat().st_size < 10
    with open(SOURCES_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for rec in records:
            w.writerow({
                "filename": rec["filename"],
                "source": "Wikimedia Commons",
                "url": rec["src_url"],
                "author": rec["author"],
                "licence": rec["licence"],
                "date_retrieved": today,
                "notes": "Phase 2 raw_web; daylight street-level review candidate",
            })


def build_contact_sheet(image_paths, out_path, cols=8, thumb=160):
    """Build a review contact sheet grid."""
    images = []
    for p in image_paths:
        try:
            img = Image.open(p).convert("RGB")
            img.thumbnail((thumb, thumb))
            images.append(img)
        except Exception:
            pass
    if not images:
        return
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (220, 220, 220))
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        sheet.paste(img, (c * thumb, r * thumb))
    sheet.save(out_path, quality=85)
    print(f"Contact sheet saved -> {out_path}")


def main():
    print("=== Phase 2: Fetching Street Images via MediaWiki API ===\n")
    search_queries = [
        "Karachi road daylight",
        "Karachi street traffic",
        "M.A. Jinnah Road Karachi",
        "Saddar Karachi street",
        "Lahore road street daylight",
        "Mall Road Lahore",
        "Rawalpindi street road",
        "Peshawar street road",
        "Islamabad avenue road",
        "Mumbai street road daylight",
        "Delhi road street daylight",
        "Dhaka street road daylight",
        "Colombo street road daylight",
        "Urban street South Asia daylight",
    ]

    seen = set()
    existing_sources = set()
    if SOURCES_CSV.exists():
        with open(SOURCES_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing_sources.add(row["filename"])
    existing_files = {p.name for p in RAW_WEB.glob("*") if p.is_file()}
    seen.update(existing_files)

    search_queries = [
        "Mumbai street traffic",
        "Connaught Place New Delhi street",
        "Delhi road traffic",
        "Dhaka street rickshaw traffic",
        "Colombo street road traffic",
        "Kathmandu street traffic",
        "Lahore road traffic",
        "Islamabad road street",
        "Rawalpindi road traffic",
        "Karachi traffic road",
        "Kolkata street traffic",
        "Chennai street road",
    ]

    collected = []
    need = max(0, 44 - len(existing_files))
    for q in search_queries:
        if len(collected) >= need + 20:
            break
        print(f"Searching: '{q}' ...")
        hits = search_commons_images(q, limit=10)
        for h in hits:
            if h["filename"] not in seen:
                seen.add(h["filename"])
                collected.append(h)
        time.sleep(RATE_LIMIT)

    print(f"\nDiscovered {len(collected)} new candidates with valid open licenses.")
    print("Downloading and resizing thumbnails to data/raw_web/ ...\n")

    downloaded = []
    source_records = []
    for info in collected:
        if len(existing_files) + len(downloaded) >= 44:
            break
        local = download_and_resize(info, RAW_WEB)
        if local:
            downloaded.append(local)
            if info["filename"] not in existing_sources:
                source_records.append(info)
                existing_sources.add(info["filename"])
            print(f"  + {local.name}")

    print(f"\nDownloaded {len(downloaded)} new images (total in raw_web: {len(list(RAW_WEB.glob('*')))}).")
    if source_records:
        append_sources(source_records)
        print(f"Updated data/SOURCES.csv (+{len(source_records)} entries).")
    build_contact_sheet(sorted(RAW_WEB.glob("*")), CONTACT_SHEET)
    print("\nPhase 2 fetch complete.")


if __name__ == "__main__":
    main()

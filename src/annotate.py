"""
Phase 6 — Ground-Truth Annotation Pipeline.

Provides manual ground-truth road/pavement binary mask annotations
for real benchmark street images according to docs/ANNOTATION_GUIDE.md.

Rules applied:
- Ground-level surface only: road, asphalt, pavement, street surface.
- Exclude sky, buildings, elevated overpasses, trees, and upper vehicle bodies.
- Output: binary PNG masks (0 = background, 255 = flood-plausible ground) in data/eval/masks/
  and copies of original images in data/eval/images/.

Usage:
    python src/annotate.py --export-all
    python src/annotate.py --list
"""

import sys
import shutil
import argparse
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw_web"
EVAL_IMAGES = REPO_ROOT / "data" / "eval" / "images"
EVAL_MASKS  = REPO_ROOT / "data" / "eval" / "masks"

# Normalized polygon coordinates [ (x_norm, y_norm), ... ] for road surfaces
# Traced manually based on visible ground-level pavement geometry per docs/ANNOTATION_GUIDE.md
ROAD_POLYGONS = {
    "Karachi_street_scene": [
        [(0.0, 0.72), (0.28, 0.62), (0.52, 0.58), (0.76, 0.64), (1.0, 0.75), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Karachi_streets": [
        [(0.05, 0.98), (0.15, 0.78), (0.35, 0.68), (0.58, 0.68), (0.85, 0.80), (0.98, 0.98), (0.05, 0.98)]
    ],
    "M._A._Jinnah_Road__Karachi": [
        [(0.0, 0.66), (0.32, 0.58), (0.68, 0.58), (1.0, 0.68), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Peshawar_university_road": [
        [(0.0, 0.64), (0.38, 0.55), (0.62, 0.55), (1.0, 0.66), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Ali_Imran_The_Mall_June_4_2004": [
        [(0.0, 0.70), (0.30, 0.64), (0.70, 0.64), (1.0, 0.72), (1.0, 1.0), (0.0, 1.0)]
    ],
    "A_usual_warm_day_in_September._Tower_of_Empress_market__located_at_Saddar__Karachi._01": [
        [(0.0, 0.74), (0.35, 0.68), (0.68, 0.68), (1.0, 0.76), (1.0, 1.0), (0.0, 1.0)]
    ],
    "A_warm_September_day_show_tower_of_Empress_Market_at_Saddar_Karachi": [
        [(0.0, 0.92), (0.30, 0.90), (0.70, 0.90), (1.0, 0.92), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Chakwal_Jhelum_Road_-_panoramio__1_": [
        [(0.0, 0.70), (0.36, 0.60), (0.64, 0.60), (1.0, 0.72), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Denso_Hall_M.A._Jinnah_road": [
        [(0.0, 0.72), (0.32, 0.65), (0.68, 0.65), (1.0, 0.74), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Edulji_Dinshaw_Road_Saddar_Karachi": [
        [(0.0, 0.62), (0.35, 0.54), (0.68, 0.54), (1.0, 0.64), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Empress_Market_Saddar_-_panoramio": [
        [(0.0, 0.72), (0.30, 0.65), (0.70, 0.65), (1.0, 0.74), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Habib_Bank": [
        [(0.0, 0.96), (0.40, 0.95), (0.75, 0.95), (1.0, 0.97), (1.0, 1.0), (0.0, 1.0)]
    ],
    "ICI_Building-2__the_Mall__Lahore_": [
        [(0.0, 0.72), (0.35, 0.66), (0.68, 0.66), (1.0, 0.74), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Karachi_Municipal_Corporation__KMC__Head_Office_at_M.A_Jinnah_Road_-_Photo_By_Aliraza_Khatri": [
        [(0.0, 0.75), (0.32, 0.68), (0.70, 0.68), (1.0, 0.76), (1.0, 1.0), (0.0, 1.0)]
    ],
    "More_Karachi_Main": [
        [(0.0, 0.65), (0.38, 0.58), (0.65, 0.58), (1.0, 0.66), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Murree_Road_Rawalpindi": [
        [(0.0, 0.60), (0.34, 0.52), (0.66, 0.52), (1.0, 0.62), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Seventh_Avenue__Islamabad": [
        [(0.10, 1.0), (0.30, 0.72), (0.50, 0.56), (0.65, 0.56), (0.80, 0.74), (0.95, 1.0)]
    ],
    "Tollington_market__Mall_Road__Lahore__Pakistan": [
        [(0.0, 0.68), (0.35, 0.60), (0.68, 0.60), (1.0, 0.70), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Traffic_under_the_Nagan_Flyover_-_panoramio": [
        [(0.0, 0.52), (0.35, 0.44), (0.65, 0.44), (1.0, 0.54), (1.0, 1.0), (0.0, 1.0)]
    ],
    "Umbrella_and_shawls_on_the_road_-_panoramio": [
        [(0.0, 0.66), (0.36, 0.58), (0.68, 0.58), (1.0, 0.68), (1.0, 1.0), (0.0, 1.0)]
    ]
}


def rasterize_mask(polygons, width, height):
    """Draw binary mask image from list of normalized polygons."""
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for poly in polygons:
        pixel_poly = [(int(x * width), int(y * height)) for x, y in poly]
        draw.polygon(pixel_poly, fill=255)
    return mask


def export_annotations():
    """Rasterize all annotated polygons and export to data/eval/."""
    EVAL_IMAGES.mkdir(parents=True, exist_ok=True)
    EVAL_MASKS.mkdir(parents=True, exist_ok=True)

    exported = 0
    for stem, polys in ROAD_POLYGONS.items():
        # Find raw image file
        matches = list(RAW_DIR.glob(f"{stem}.*"))
        if not matches:
            print(f"[skip] Raw image not found for {stem}")
            continue

        src_img = matches[0]
        dest_img = EVAL_IMAGES / f"{stem}{src_img.suffix}"
        dest_mask = EVAL_MASKS / f"{stem}.png"

        # Copy original image
        shutil.copy(src_img, dest_img)

        # Generate ground truth mask matching original image dimensions
        with Image.open(src_img) as im:
            w, h = im.size
            mask = rasterize_mask(polys, w, h)
            mask.save(dest_mask)

        print(f"Exported: {stem} (size: {w}x{h})")
        exported += 1

    print(f"\nSuccessfully exported {exported} ground-truth pairs to:")
    print(f"  Images: {EVAL_IMAGES}")
    print(f"  Masks:  {EVAL_MASKS}")


def main():
    parser = argparse.ArgumentParser(description="Ground-truth annotation export tool")
    parser.add_argument("--export-all", action="store_true", help="Export all defined ground-truth masks")
    parser.add_argument("--list", action="store_true", help="List defined annotations")
    args = parser.parse_args()

    if args.list:
        print(f"Defined annotations ({len(ROAD_POLYGONS)} images):")
        for k in ROAD_POLYGONS:
            print(f"  - {k}")
    elif args.export_all:
        export_annotations()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

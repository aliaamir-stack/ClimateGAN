"""
Phase 6 — Ground-Truth Annotation Pipeline (Held-Out Evaluation Split B).

Exports 20 held-out 640x640 centre-cropped evaluation images and their manually
traced ground-truth binary road/pavement masks into data/eval/images/ and
data/eval/masks/.

Strictly disjoint from Split A (results/inferences/ & painter_rubric_*.csv),
fulfilling Section 4 (Data split) of ClimateGAN_Project_Proposal.pdf.

Rules applied per docs/ANNOTATION_GUIDE.md:
- INCLUDE (255): ground-level road, asphalt, paved street/driveway/footpath.
- EXCLUDE (0): sky, buildings/pillars/walls, vegetation/hedges/raised lawns,
  rubble mounds, upper vehicle bodies, and foreground pedestrians/riders.

Usage:
    python src/annotate.py --export-all
    python src/annotate.py --list
"""

import shutil
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw_web"
EVAL_IMAGES = REPO_ROOT / "data" / "eval" / "images"
EVAL_MASKS = REPO_ROOT / "data" / "eval" / "masks"
TARGET_SIZE = 640

# Held-out Split B: 20 street scenes (ZERO overlap with Split A demo/rubric set).
# Coordinates are normalized [0, 1] in the 640x640 EXIF-corrected centre-crop frame.
# Each entry has {"include": [...polys...], "exclude": [...polys...]}.
ANNOTATIONS = {
    "25_Feb_2011_Colombo_Kilmore_looking_north": {
        "include": [
            [(0.0, 0.56), (0.35, 0.67), (0.55, 0.71), (1.0, 0.78), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.40, 0.66), (0.46, 0.66), (0.47, 0.76), (0.40, 0.76)],  # traffic cone
        ],
    },
    "A_View_of_Connaught_Place__New_Delhi": {
        "include": [
            [(0.0, 0.77), (0.35, 0.72), (1.0, 0.73), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.66), (0.14, 0.66), (0.14, 0.88), (0.0, 0.88)],  # left motorcycle/hedge
        ],
    },
    "Al_Mahmud_s_Rickshaw_Ride_Through_Dhaka": {
        "include": [
            [(0.0, 0.56), (0.30, 0.55), (0.70, 0.55), (1.0, 0.56), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.05, 0.34), (0.24, 0.34), (0.24, 0.85), (0.05, 0.85)],  # left cyclist
            [(0.21, 0.21), (0.54, 0.21), (0.51, 0.99), (0.25, 0.99)],  # rickshaw puller + front wheel
            [(0.48, 0.16), (0.76, 0.16), (0.76, 0.84), (0.48, 0.84)],  # rickshaw hood & passenger
            [(0.77, 0.34), (0.88, 0.34), (0.88, 0.66), (0.77, 0.66)],  # right pedestrian
        ],
    },
    "Delivery_rickshaw_in_old_Dhaka__8474601815_": {
        "include": [
            [(0.0, 0.68), (0.45, 0.66), (1.0, 0.72), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.50), (0.21, 0.50), (0.21, 0.78), (0.0, 0.78)],    # left cart
            [(0.25, 0.72), (0.53, 0.46), (0.64, 0.46), (0.58, 0.99), (0.25, 0.99)],  # cyclist & wheel
            [(0.64, 0.46), (1.0, 0.46), (1.0, 0.94), (0.64, 0.94)],    # cargo box & rear wheel
        ],
    },
    "Faysal_Bank__Shahrah-e-Faisal__Karachi_2": {
        "include": [
            [(0.0, 0.72), (0.40, 0.71), (1.0, 0.65), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.58), (0.19, 0.58), (0.19, 0.99), (0.0, 0.99)],    # standing person left
            [(0.19, 0.65), (0.99, 0.55), (0.99, 0.85), (0.19, 0.85)],  # parked motorcycles row
            [(0.28, 0.82), (0.40, 0.60), (0.74, 0.58), (1.0, 0.68), (1.0, 0.99), (0.26, 0.99)],  # white car + fg bike
        ],
    },
    "House_of_founder_of_Pakistan_Mohammad_Ali_Jinnah___his_sister_Fatima_Jinnah_01": {
        "include": [
            [(0.0, 0.72), (0.49, 0.72), (0.50, 0.74), (1.0, 0.74), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.32, 0.60), (0.54, 0.60), (0.54, 0.80), (0.32, 0.80)],  # parked car & motorbike
        ],
    },
    "House_of_founder_of_Pakistan_Mohammad_Ali_Jinnah___his_sister_Fatima_Jinnah_02": {
        "include": [
            [(0.61, 0.73), (0.85, 0.73), (1.0, 0.95), (1.0, 1.0), (0.50, 1.0)],
            [(0.0, 0.90), (0.51, 0.90), (0.51, 1.0), (0.0, 1.0)],
        ],
        "exclude": [],
    },
    "Karachi_Municipal_Corporation__KMC__Head_Office_at_M.A_Jinnah_Road_-_Photo_By_Aliraza_Khatri": {
        "include": [
            [(0.0, 0.91), (0.40, 0.86), (0.75, 0.85), (1.0, 0.84), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.72, 0.83), (1.0, 0.83), (1.0, 0.92), (0.72, 0.92)],  # kerb planters/cars right
        ],
    },
    "Lahore_Museum___Mall_Road___Lahore__15693345295_": {
        "include": [
            [(0.0, 0.91), (1.0, 0.91), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [],
    },
    "Traffic_in_Mumbai_2009": {
        "include": [
            [(0.0, 0.85), (0.16, 0.78), (0.52, 0.78), (0.78, 0.72), (1.0, 0.72), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.45), (0.16, 0.45), (0.16, 0.86), (0.0, 0.86)],    # left blue truck
            [(0.16, 0.44), (0.50, 0.44), (0.50, 0.79), (0.16, 0.79)],  # center truck
            [(0.24, 0.52), (0.46, 0.52), (0.46, 0.95), (0.24, 0.99)],  # two cyclists
            [(0.53, 0.42), (0.74, 0.42), (0.74, 0.98), (0.53, 0.98)],  # cargo cycle + rider
            [(0.75, 0.61), (1.0, 0.59), (1.0, 1.0), (0.76, 1.0)],      # two boys walking right
        ],
    },
    "Mckinnons_Building_on_I.I._Chundrigar_Road_in_Karachi__1_": {
        "include": [
            [(0.0, 0.94), (0.52, 1.0), (0.0, 1.0)]
        ],
        "exclude": [],
    },
    "Military_College_of_Signals_gate": {
        "include": [
            [(0.48, 0.53), (0.64, 0.53), (0.82, 0.65), (1.0, 0.77), (1.0, 1.0), (0.63, 1.0), (0.60, 0.72)]
        ],
        "exclude": [],
    },
    "Mumbai__India__21007866768_": {
        "include": [
            [(0.0, 0.84), (0.56, 0.50), (0.73, 0.50), (0.98, 0.65), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.58), (0.36, 0.49), (0.45, 0.66), (0.16, 0.88), (0.0, 0.88)],    # red double-decker bus
            [(0.18, 0.65), (0.58, 0.50), (0.64, 0.74), (0.42, 0.99), (0.14, 0.99)],  # dense taxi column
            [(0.46, 0.62), (0.68, 0.50), (0.74, 0.66), (0.58, 0.84)],                # mid lane cars
            [(0.78, 0.62), (0.99, 0.62), (0.99, 0.78), (0.78, 0.78)],                # right parked van
        ],
    },
    "My_Peshawar__Easby_Road__Bradford_-_geograph.org.uk_-_8054907": {
        "include": [
            [(0.0, 0.82), (0.25, 0.79), (0.65, 0.77), (1.0, 0.77), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.79), (0.28, 0.78), (0.28, 0.96), (0.0, 0.98)],                  # dark car left
            [(0.12, 1.0), (0.18, 0.81), (0.34, 0.73), (0.55, 0.74), (0.72, 0.87), (0.73, 1.0)],  # blue car fg
            [(0.61, 0.80), (0.69, 0.74), (0.87, 0.74), (0.92, 0.84), (0.62, 0.86)],  # white car right
        ],
    },
    "Palm_Beach_Road__Belapur__Navi_Mumbai": {
        "include": [
            [(0.0, 0.62), (0.50, 0.62), (1.0, 0.62), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.74, 0.58), (1.0, 0.58), (1.0, 0.66), (0.74, 0.66)],  # parked white cars on far right shoulder
        ],
    },
    "Rickshaw_Parking_at_Dhaka__9601873282_": {
        "include": [
            [(0.0, 0.86), (0.35, 0.85), (0.70, 0.83), (1.0, 0.82), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.72), (0.78, 0.72), (0.78, 0.88), (0.0, 0.92)],  # parked rickshaw lower wheels/frames
        ],
    },
    "Shakhari_Bazar_in_Dhaka": {
        "include": [
            [(0.0, 0.88), (1.0, 0.88), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.55), (0.50, 0.55), (0.50, 0.99), (0.0, 0.99)],  # foreground riders & rickshaw body left
            [(0.52, 0.60), (0.98, 0.60), (0.98, 0.99), (0.52, 0.99)], # foreground rickshaw right
        ],
    },
    "Thattai_compound_M.A_JINNAH_ROAD_karachi_pakistan_haddid_uddin_-_panoramio": {
        "include": [
            [(0.0, 0.72), (0.36, 0.66), (0.52, 0.66), (0.85, 0.74), (1.0, 0.78), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.59), (0.28, 0.59), (0.28, 0.79), (0.0, 0.82)],    # white car left
            [(0.54, 0.56), (0.86, 0.56), (0.86, 0.82), (0.54, 0.82)],  # dark car right
            [(0.18, 0.75), (0.58, 0.75), (0.64, 0.99), (0.16, 0.99)],  # foreground parked motorcycle
            [(0.0, 0.72), (0.12, 0.72), (0.12, 0.99), (0.0, 0.99)],    # person standing far left
        ],
    },
    "Traffic_in_Mumbai": {
        "include": [
            [(0.0, 0.86), (1.0, 0.86), (1.0, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.0, 0.70), (0.38, 0.70), (0.38, 0.99), (0.0, 0.99)],    # crowd left
            [(0.40, 0.66), (0.66, 0.66), (0.66, 0.98), (0.40, 0.98)],  # white van
            [(0.68, 0.74), (1.0, 0.74), (1.0, 0.99), (0.68, 0.99)],    # crowd right
        ],
    },
    "Umbrella_and_shawls_on_the_road_-_panoramio": {
        "include": [
            [(0.0, 0.69), (0.12, 0.63), (0.36, 0.56), (0.45, 0.56), (0.64, 0.64), (0.81, 1.0), (0.0, 1.0)]
        ],
        "exclude": [
            [(0.08, 0.60), (0.31, 0.60), (0.31, 0.76), (0.08, 0.76)],  # parked white car
        ],
    },
}


def preprocess_crop640(img_path: Path) -> Image.Image:
    """EXIF-correct, resize smallest side -> 640, centre-crop 640x640."""
    img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    w, h = img.size
    if h < w:
        nh, nw = TARGET_SIZE, int(round(TARGET_SIZE * w / h))
    else:
        nh, nw = int(round(TARGET_SIZE * h / w)), TARGET_SIZE
    img_r = img.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - TARGET_SIZE) // 2
    top = (nh - TARGET_SIZE) // 2
    return img_r.crop((left, top, left + TARGET_SIZE, top + TARGET_SIZE))


def rasterize_annotation(spec: dict, size: int = TARGET_SIZE) -> Image.Image:
    """Rasterize include polygons (255) and subtract exclude polygons (0)."""
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    for poly in spec.get("include", []):
        pts = [(int(round(x * size)), int(round(y * size))) for x, y in poly]
        draw.polygon(pts, fill=255)
    for poly in spec.get("exclude", []):
        pts = [(int(round(x * size)), int(round(y * size))) for x, y in poly]
        draw.polygon(pts, fill=0)
    return mask


def export_annotations():
    """Clean and export all 20 held-out Split B pairs at 640x640 into data/eval/."""
    for d in (EVAL_IMAGES, EVAL_MASKS):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    exported = 0
    for stem, spec in ANNOTATIONS.items():
        matches = list(RAW_DIR.glob(f"{stem}.*"))
        if not matches:
            print(f"[skip] Raw image not found for {stem}")
            continue
        src_img = matches[0]
        dest_img = EVAL_IMAGES / f"{stem}.png"
        dest_mask = EVAL_MASKS / f"{stem}_mask.png"

        cropped = preprocess_crop640(src_img)
        cropped.save(dest_img)

        mask = rasterize_annotation(spec, size=TARGET_SIZE)
        mask.save(dest_mask)
        exported += 1
        print(f"Exported: {stem} (640x640)")

    print(f"\nExported {exported} held-out Split B pairs to:")
    print(f"  Images: {EVAL_IMAGES}")
    print(f"  Masks:  {EVAL_MASKS}")


def main():
    parser = argparse.ArgumentParser(description="Ground-truth annotation export tool (Split B)")
    parser.add_argument("--export-all", action="store_true", help="Export all 20 held-out evaluation pairs")
    parser.add_argument("--list", action="store_true", help="List defined Split B images")
    args = parser.parse_args()

    if args.list:
        print(f"Defined Split B annotations ({len(ANNOTATIONS)} images):")
        for k in ANNOTATIONS:
            print(f"  - {k}")
    elif args.export_all:
        export_annotations()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

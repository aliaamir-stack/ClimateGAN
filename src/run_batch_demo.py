"""
Phase 3 — Batch Demo Inference on Split A (20 clean dry street scenes).

Strictly disjoint from Split B (data/eval/).
Generates:
  results/inferences/<stem>_mask.png         (binary 0/255 mask, 640x640)
  results/inferences/<stem>_flooded.png      (Painter output, 640x640)
  results/inferences/<stem>_comparison.jpg   (aligned Input | Mask | Flooded with disclaimer)
  results/contact_sheet_20_inferences.jpg    (master contact sheet with mandatory disclaimer)

Usage:
    python src/run_batch_demo.py
"""

import sys
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from infer import run_masker, run_painter, preprocess_image_pil

RAW_DIR = REPO_ROOT / "data" / "raw_web"
OUT_DIR = REPO_ROOT / "results" / "inferences"
CONTACT_SHEET = REPO_ROOT / "results" / "contact_sheet_20_inferences.jpg"
DISCLAIMER = "AI-generated flood scenario - not a forecast"

# Split A: 20 clean dry daylight street scenes (disjoint from Split B eval set).
SPLIT_A_FILES = [
    "A_usual_warm_day_in_September._Tower_of_Empress_market__located_at_Saddar__Karachi._02.jpg",
    "AWT_Plaza_on_I.I._Chundrigar_Road_in_Karachi__2_.jpg",
    "Ali_Imran_The_Mall_June_4_2004.jpg",
    "Chakwal_Jhelum_Road_-_panoramio__1_.jpg",
    "Clifton_Overpass_-_panoramio.jpg",
    "Denso_Hall_M.A._Jinnah_road.JPG",
    "Faysal_Bank__Shahrah-e-Faisal__Karachi.jpg",
    "Federal_B_Area_Karachi.jpg",
    "ICI_Building-2__the_Mall__Lahore_.JPG",
    "Karachi-Shahrah-e-Faisal_boulevard.jpg",
    "Karachi_street_scene.jpg",
    "Karachi_streets.jpg",
    "M._A._Jinnah_Road__Karachi.jpg",
    "M_.A_Jinah_Road_Denso_Hall_-_panoramio.jpg",
    "More_Karachi_Main.jpg",
    "Murree_Road_Rawalpindi.jpg",
    "Peshawar_university_road.jpg",
    "Saddar_Town__Karachi__Pakistan_-_panoramio.jpg",
    "Tollington_market__Mall_Road__Lahore__Pakistan.jpg",
    "Traffic_under_the_Nagan_Flyover_-_panoramio.jpg",
]


def _get_font(size=16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def save_comparison(inp_pil, mask_arr, flooded_pil, out_path, stem):
    """Save aligned 640x640 3-panel comparison strip with mandatory disclaimer."""
    W = 320
    inp_r = inp_pil.resize((W, W), Image.Resampling.BILINEAR)
    mask_bin = ((mask_arr > 0.5).astype(np.uint8) * 255)
    mask_r = Image.fromarray(mask_bin).convert("RGB").resize((W, W), Image.Resampling.NEAREST)
    flood_r = flooded_pil.resize((W, W), Image.Resampling.BILINEAR)

    strip = Image.new("RGB", (W * 3, W + 28), (22, 22, 22))
    strip.paste(inp_r, (0, 28))
    strip.paste(mask_r, (W, 28))
    strip.paste(flood_r, (W * 2, 28))

    draw = ImageDraw.Draw(strip)
    font = _get_font(14)
    draw.text((6, 6), f"{stem[:42]}  |  Input  |  Mask  |  Flooded  |  {DISCLAIMER}", fill=(255, 110, 110), font=font)
    strip.save(out_path, quality=90)
    return strip


def build_master_sheet(strips):
    """Arrange 20 comparison strips into a 2-column master contact sheet."""
    cols = 2
    sw, sh = strips[0][1].size
    rows = (len(strips) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * sw, rows * sh + 36), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (12, 8),
        f"ClimateGAN 20-Scene Demo Gallery (Split A) — {DISCLAIMER}",
        fill=(255, 80, 80),
        font=_get_font(18),
    )
    for idx, (_, strip) in enumerate(strips):
        r, c = divmod(idx, cols)
        sheet.paste(strip, (c * sw, r * sh + 36))
    sheet.save(CONTACT_SHEET, quality=88)
    print(f"Master contact sheet -> {CONTACT_SHEET}")


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    strips = []
    for i, fname in enumerate(SPLIT_A_FILES, 1):
        img_path = RAW_DIR / fname
        if not img_path.exists():
            print(f"[skip] missing {fname}")
            continue
        stem = img_path.stem
        print(f"[{i:2d}/20] Inferring {stem} ...", flush=True)
        inp_pil = preprocess_image_pil(img_path)
        mask = run_masker(img_path)
        flooded = run_painter(img_path, mask)

        mask_img = Image.fromarray(((mask > 0.5).astype(np.uint8) * 255))
        mask_img.save(OUT_DIR / f"{stem}_mask.png")
        flooded.save(OUT_DIR / f"{stem}_flooded.png")
        strip = save_comparison(inp_pil, mask, flooded, OUT_DIR / f"{stem}_comparison.jpg", stem)
        strips.append((stem, strip))

    if strips:
        build_master_sheet(strips)
    print(f"Done. Generated {len(strips)} Split A demo inferences in {OUT_DIR}.")


if __name__ == "__main__":
    main()

"""
Phase 4 — Evaluation pipeline.

Reads  : data/eval/images/*.jpg|png
         data/eval/masks/*.png   (binary 0/255 or 0/1)

Writes : results/metrics_per_image.csv
         results/metrics_summary.csv
         results/overlays/          (input | pred mask | GT mask)
         results/best_5/ and results/worst_5/

Usage:
    python src/evaluate.py [--mode sim_sanity]

If data/eval/masks/ is empty → exits with "no reference masks yet".
--mode sim_sanity  → labels all outputs as sanity-check only (Phase 5).
"""

import sys
import csv
import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure src/ importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from metrics import compute_metrics
from infer import run_masker, preprocess_image_pil, preprocess_mask_array

EVAL_IMAGES = REPO_ROOT / "data" / "eval" / "images"
EVAL_MASKS  = REPO_ROOT / "data" / "eval" / "masks"
RESULTS     = REPO_ROOT / "results"
OVERLAYS    = RESULTS / "overlays"
BEST_DIR    = RESULTS / "best_5"
WORST_DIR   = RESULTS / "worst_5"


def find_pairs():
    """Return sorted list of (image_path, mask_path) for matched pairs."""
    img_exts = {".jpg", ".jpeg", ".png"}
    images = {p.stem: p for p in EVAL_IMAGES.iterdir() if p.suffix.lower() in img_exts}
    masks  = {}
    if EVAL_MASKS.exists():
        for p in EVAL_MASKS.iterdir():
            if p.suffix.lower() in img_exts:
                stem = p.stem[:-5] if p.stem.endswith("_mask") else p.stem
                masks[stem] = p
    common = sorted(set(images) & set(masks))
    return [(images[s], masks[s]) for s in common]


def load_mask_as_binary(mask_path: Path) -> np.ndarray:
    """Load and crop/resize a mask PNG to align with 640x640 Masker output."""
    return preprocess_mask_array(mask_path)


def make_overlay(img_path, pred_mask, gt_mask, out_path, label=""):
    """Save a 3-panel overlay: 640x640 cropped input | pred | ground truth."""
    SZ = 213  # ~640/3
    img = preprocess_image_pil(img_path).resize((SZ, SZ), Image.Resampling.BILINEAR)
    pred_vis = Image.fromarray((pred_mask * 255).astype(np.uint8)).convert("RGB").resize((SZ, SZ), Image.Resampling.NEAREST)
    gt_vis   = Image.fromarray((gt_mask * 255).astype(np.uint8)).convert("RGB").resize((SZ, SZ), Image.Resampling.NEAREST)

    combined = Image.new("RGB", (SZ * 3, SZ + 20), (30, 30, 30))
    combined.paste(img, (0, 20))
    combined.paste(pred_vis, (SZ, 20))
    combined.paste(gt_vis, (SZ * 2, 20))

    draw = ImageDraw.Draw(combined)
    draw.text((2, 2), f"Input  |  Pred mask  |  GT mask  {label}", fill=(220, 220, 220))
    combined.save(out_path)


def summarise(rows):
    """Return dict of mean, std, median, N for iou/precision/recall."""
    if not rows:
        return {}
    keys = ["iou", "precision", "recall"]
    out = {"N": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows]
        out[f"{k}_mean"]   = round(float(np.mean(vals)), 4)
        out[f"{k}_std"]    = round(float(np.std(vals)), 4)
        out[f"{k}_median"] = round(float(np.median(vals)), 4)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="", help="Pass 'sim_sanity' for Phase 5 labelling.")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    sim_mode = args.mode == "sim_sanity"
    label_suffix = " [SANITY CHECK ONLY — model trained on this domain]" if sim_mode else ""

    # Check masks directory
    pairs = find_pairs()
    if not pairs:
        mask_files = list(EVAL_MASKS.iterdir()) if EVAL_MASKS.exists() else []
        if not mask_files:
            print("no reference masks yet")
            sys.exit(0)
        else:
            print(f"[warn] Found {len(mask_files)} masks but no matching images in eval/images.")
            sys.exit(1)

    print(f"Found {len(pairs)} image/mask pairs.")
    if sim_mode:
        print("⚠  SIM SANITY MODE: Model trained on this domain; not held-out; sanity check only.\n")

    for d in (OVERLAYS, BEST_DIR, WORST_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for img_path, mask_path in pairs:
        stem = img_path.stem
        print(f"  Processing {stem} ...", end=" ", flush=True)

        try:
            pred = run_masker(img_path)
            gt   = load_mask_as_binary(mask_path)
            m    = compute_metrics(pred, gt, threshold=args.threshold)
            m["image_id"] = stem
            rows.append(m)

            overlay_path = OVERLAYS / f"{stem}_overlay.jpg"
            make_overlay(img_path, (pred > args.threshold).astype(np.float32),
                         gt, overlay_path, label=label_suffix)
            print(f"IoU={m['iou']:.3f}")
        except Exception as e:
            print(f"FAILED: {e}")

    if not rows:
        print("No results computed.")
        sys.exit(1)

    # --- Per-image CSV ---
    per_img_csv = RESULTS / "metrics_per_image.csv"
    fieldnames = ["image_id", "iou", "precision", "recall", "tp", "fp", "fn", "tn"]
    with open(per_img_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})
    print(f"\nPer-image metrics → {per_img_csv}")

    # --- Summary CSV ---
    summary = summarise(rows)
    summary_csv = RESULTS / "metrics_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
    print(f"Summary           → {summary_csv}")
    print(f"\nMean IoU: {summary['iou_mean']:.4f} ± {summary['iou_std']:.4f} (N={summary['N']})")

    # --- Best / Worst 5 ---
    sorted_rows = sorted(rows, key=lambda r: r["iou"])
    for r in sorted_rows[:5]:
        src = OVERLAYS / f"{r['image_id']}_overlay.jpg"
        if src.exists():
            shutil.copy(src, WORST_DIR / src.name)
    for r in sorted_rows[-5:]:
        src = OVERLAYS / f"{r['image_id']}_overlay.jpg"
        if src.exists():
            shutil.copy(src, BEST_DIR / src.name)
    print(f"Best 5  → {BEST_DIR}")
    print(f"Worst 5 → {WORST_DIR}")

    if sim_mode:
        print("\n⚠  All above outputs labelled as SANITY CHECK ONLY.")
        print("   Model trained on this domain; not held-out; not generalisation evidence.")


if __name__ == "__main__":
    main()

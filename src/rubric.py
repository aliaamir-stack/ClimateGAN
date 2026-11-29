"""
Phase 7 — Painter rubric helpers.

Writes results/painter_rubric.csv template, merges two raters' CSV files,
and reports mean scores and agreement.

Usage:
    # Create blank rubric for rater to fill in:
    python src/rubric.py --create --rater "rater1"

    # Merge two completed rubrics:
    python src/rubric.py --merge results/painter_rubric_rater1.csv results/painter_rubric_rater2.csv
"""

import sys
import csv
import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"

RUBRIC_COLS = [
    "image_id", "rater",
    "water_realism",        # 1-5
    "reflections",          # 1-5
    "mask_boundary_quality", # 1-5
    "scene_consistency",    # 1-5
    "notes",
]
SCORE_COLS = ["water_realism", "reflections", "mask_boundary_quality", "scene_consistency"]


def create_rubric(image_ids, rater_name):
    out = RESULTS / f"painter_rubric_{rater_name}.csv"
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUBRIC_COLS)
        w.writeheader()
        for img_id in image_ids:
            w.writerow({
                "image_id": img_id,
                "rater": rater_name,
                "water_realism": "",
                "reflections": "",
                "mask_boundary_quality": "",
                "scene_consistency": "",
                "notes": "",
            })
    print(f"Blank rubric created → {out}")
    print("Fill in scores 1-5 for each image, then run --merge.")


def load_rubric(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def merge_rubrics(path1, path2):
    r1 = {r["image_id"]: r for r in load_rubric(path1)}
    r2 = {r["image_id"]: r for r in load_rubric(path2)}
    common = sorted(set(r1) & set(r2))
    if not common:
        print("[error] No common image_ids found between the two rubrics.")
        sys.exit(1)

    rater1 = Path(path1).stem.replace("painter_rubric_", "")
    rater2 = Path(path2).stem.replace("painter_rubric_", "")

    agreements = {col: [] for col in SCORE_COLS}
    merged_rows = []
    for img_id in common:
        a, b = r1[img_id], r2[img_id]
        row = {"image_id": img_id}
        for col in SCORE_COLS:
            try:
                va, vb = float(a[col]), float(b[col])
                row[f"{col}_{rater1}"] = va
                row[f"{col}_{rater2}"] = vb
                row[f"{col}_mean"] = round((va + vb) / 2, 2)
                row[f"{col}_abs_diff"] = round(abs(va - vb), 2)
                agreements[col].append(abs(va - vb))
            except (ValueError, KeyError):
                row[f"{col}_{rater1}"] = a.get(col, "")
                row[f"{col}_{rater2}"] = b.get(col, "")
                row[f"{col}_mean"] = ""
                row[f"{col}_abs_diff"] = ""
        row["notes_combined"] = f"{rater1}: {a.get('notes','')} | {rater2}: {b.get('notes','')}"
        merged_rows.append(row)

    # Save merged CSV
    out = RESULTS / "painter_rubric_merged.csv"
    fieldnames = ["image_id"] + [
        f"{c}_{x}" for c in SCORE_COLS for x in [rater1, rater2, "mean", "abs_diff"]
    ] + ["notes_combined"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged_rows)
    print(f"Merged rubric → {out}\n")

    # Print agreement summary
    print("=== Inter-Rater Agreement (mean absolute difference, lower = better) ===")
    for col, diffs in agreements.items():
        if diffs:
            print(f"  {col:<30} MAD = {np.mean(diffs):.2f} ± {np.std(diffs):.2f}")

    # Print overall means
    print("\n=== Mean Scores (across all images, both raters) ===")
    for col in SCORE_COLS:
        all_scores = []
        for img_id in common:
            for src in [r1, r2]:
                try:
                    all_scores.append(float(src[img_id][col]))
                except (ValueError, KeyError):
                    pass
        if all_scores:
            print(f"  {col:<30} {np.mean(all_scores):.2f} ± {np.std(all_scores):.2f} (N={len(all_scores)})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true", help="Create blank rubric")
    parser.add_argument("--rater", default="rater1", help="Rater name for --create")
    parser.add_argument("--merge", nargs=2, metavar="CSV", help="Merge two rubric CSVs")
    args = parser.parse_args()

    if args.create:
        # Discover Split A demo images from results/inferences/
        flood_imgs = sorted((RESULTS / "inferences").glob("*_flooded.png"))
        if flood_imgs:
            ids = [p.stem[:-8] for p in flood_imgs[:20]]
        else:
            raw_imgs = sorted((REPO_ROOT / "data" / "raw_web").glob("*"))[:20]
            ids = [p.stem for p in raw_imgs] or [f"image_{i:03d}" for i in range(20)]
        create_rubric(ids, args.rater)
    elif args.merge:
        merge_rubrics(args.merge[0], args.merge[1])
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

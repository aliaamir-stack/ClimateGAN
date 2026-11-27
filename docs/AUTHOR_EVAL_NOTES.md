# Author Evaluation Notes

> Summarised from `eval_masker.py` and `USAGE.md` by reading the source directly.
> Do NOT adapt `eval_masker.py` before Phase 4; this document is reference-only.

---

## 1. `apply_events.py` — Inference CLI

### Key CLI flags

| Flag | Default | Notes |
|------|---------|-------|
| `-i / --images_paths` | *(required)* | Input directory of images |
| `-o / --output_path` | `None` | Output directory; nothing written if omitted |
| `-r / --resume_path` | `None` | Path to **Masker** folder (must contain `opts.yaml` + `checkpoints/`) |
| `-b / --batch_size` | 4 | Batch size; forced to 1 with `--keep_ratio_128` |
| `-t / --target_size` | 640 | Output resolution; must be a multiple of 128 |
| `-f / --flood_mask_binarization` | 0.5 | Threshold for mask binarization; `-1` → soft mask |
| `--half` | False | float16 half-precision — **GPU only**, omit on CPU |
| `--save_masks` | False | Also saves binary masks alongside event images |
| `--keep_ratio_128` | False | Resize to nearest 128-multiple instead of fixed 640×640 |
| `--max_im_width` | -1 | Cap width when using `--keep_ratio_128` |
| `--no_cloudy` | False | Skip cloudy intermediate; more colourful but less realistic |
| `--fuse` | False | Batch-norm fusion to speed up CPU inference |
| `--overwrite` | False | Overwrite existing output directory |
| `-n / --n_images` | -1 | Limit number of images processed |

### Image preprocessing pipeline (applied inside the script)
1. Read image with `skimage.io.imread`.
2. RGBA → RGB via `rgba2rgb` if needed.
3. Without `--keep_ratio_128`: resize smallest side → `target_size`, then centre-crop to `target_size × target_size`; output is `float32` in `[0, 1]`.
4. With `--keep_ratio_128`: resize to nearest multiples of 128 ≤ `max_im_width`.
5. Rescale `[0, 1]` → `[-1, 1]` before passing to the model.

### Output file naming convention
`{stem}_{event}_{width}[_AR][_no_cloudy].png`

Events generated: **flood**, **wildfire**, **smog** (all three by default via `trainer.infer_all()`).

### Key method call chain (USAGE.md, Example section)
```python
trainer = Trainer.resume_from_path(model_path, new_exp=None, inference=True)
xs = PrepareInference()(im_paths)         # 1×3×640×640 float in [-1, 1]
xs = [x.to(trainer.device) for x in xs]
ys = [trainer.compute_flood(x, bin_value=0.5) for x in xs]
```

`trainer.infer_all()` is the high-level batch call used in `apply_events.py`.
`trainer.G.mask(x=x)` returns the raw float mask.
`trainer.G.paint(m, x)` runs the Painter given a binarized mask `m` and image `x`.
`trainer.compute_flood(x, bin_value=0.5)` combines both.

---

## 2. `eval_masker.py` — Mask Evaluation Script

> **Status:** This script requires Comet.ml, a CUDA device hardcoded in `get_inferences()`
> (`device = torch.device("cuda:0")`), and SLURM environment paths. We will NOT run it
> directly; instead Phase 4 builds our own `src/evaluate.py` inspired by its metric logic.

### CLI flags

| Flag | Default | Notes |
|------|---------|-------|
| `--model` | *(required)* | Path to pretrained model directory |
| `--images_dir` | Mila cluster path | Directory of test images |
| `--labels_dir` | Mila cluster path | Directory of ground-truth label images |
| `--image_size` | 640 | Resize target |
| `--max_files` | -1 | Limit loaded samples |
| `--bin_value` | 0.5 | Mask binarization threshold |
| `--plot` | False | Plot prediction overlays |
| `--write_metrics` | False | Write CSV + maps to model directory |
| `--load_metrics` | False | Load cached predictions instead of re-computing |
| `--output_csv` | None | Filename for multi-model comparison CSV |

### Label encoding: 3-class scheme
The authors use a **3-class** label scheme (not simple binary):

| Class | Value | Meaning |
|-------|-------|---------|
| `cannot` | 0 | Water cannot appear here (sky, buildings above waterline) |
| `must` | 1 | Water must appear here |
| `may` | 2 | Water may or may not appear here |

Encoded via `encode_mask_label(label, "flood")` from `climategan.data`.

### Metrics computed by `masker_classification_metrics()`

| Metric | Key | Description |
|--------|-----|-------------|
| TPR / Recall | `tpr` | True positive rate on `must` class |
| TNR / Specificity | `tnr` | True negative rate on `cannot` class |
| FPR | `fpr` | False positive rate |
| FNR / Miss rate | `fnr` | False negative rate |
| May positive rate | `mpr` | Predicted positive on `may` regions |
| May negative rate | `mnr` | Predicted negative on `may` regions |
| Accuracy | `accuracy` | Ignoring `may` class |
| Error | `error` | 1 - accuracy |
| F0.05 score | `f05` | Weighted F-score with β=0.05 (precision-heavy) |
| Precision | `precision` | — |
| Accuracy (must+may) | `accuracy_must_may` | Ignoring `cannot` |
| Edge coherence | `edge_coherence` | `edges_coherence_std_min(pred, label)` — boundary alignment metric |

**Key metrics** (authors' primary indicators): `f05`, `error`, `edge_coherence`, `mnr`.

### Thresholding scheme (authors' targets)
```
tpr ≥ 0.95, tnr ≥ 0.95, fpr ≤ 0.05, fpt ≤ 0.01
fnr ≤ 0.05, fnt ≤ 0.01, accuracy ≥ 0.95, error ≤ 0.05
f05 ≥ 0.95, precision ≥ 0.95, edge_coherence ≤ 0.02
```

### Image preprocessing in eval_masker.py
`crop_and_resize(image_path, label_path)`:
- Resize smallest side → 640, keeping aspect ratio.
- Centre-crop to 640×640.
- Labels resized with `order=0` (nearest-neighbour, no interpolation of class values).

### Hardcoded CUDA / cluster dependencies — NOT runnable as-is
- `device = torch.device("cuda:0")` hardcoded in `get_inferences()`.
- Paths default to `/miniscratch/_groups/ccai/...` (Mila HPC cluster).
- Comet.ml `Experiment()` required at top-level (will crash without API key).
- **SLURM_TMPDIR** env var required for output path.

---

## 3. What we adapt in Phase 4 (`src/evaluate.py`)

| Author code | Our adaptation | Why |
|-------------|----------------|-----|
| 3-class label scheme | Simplified **binary** (flood / no-flood) | We will annotate binary masks; 3-class requires specialised annotation tool |
| CUDA hardcoded | CPU-compatible with device auto-detect | No NVIDIA GPU available |
| Comet.ml required | Comet logging disabled | Optional per project rules |
| SLURM path handling | Local paths from `data/eval/` | Local Windows environment |
| F0.05 primary metric | Report IoU, precision, recall (simpler, standard) | Clearer for course evaluation; we note the authors' preference for F0.05 |

---

## 4. Data format expected by apply_events.py

- **Input:** directory of `.jpg` / `.png` images (any resolution; will be resized).
- **Output:** PNG files, one per event per input image.
- **Masks** (with `--save_masks`): saved alongside event images.
- **Resume path** points to the **Masker** directory, which must contain:
  - `opts.yaml` (includes path to Painter weights via `load_paths.p` or `val.val_painter`)
  - `checkpoints/latest_ckpt.pth`

Our weights satisfy this layout at `config/release-github-v1/model/masker/`.

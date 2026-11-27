# ClimateGAN — Pipeline Documentation

> Phase 3 · FAST-NUCES Karachi GenAI Project Fall 2026

## Overview

ClimateGAN inference runs in two stages:

```
Input image (any JPEG/PNG)
        │
        ▼
   [Preprocessing]
   • Read → RGB
   • Resize smallest side → 640
   • Centre-crop → 640×640
   • Normalise [0,255] → [−1, +1]
        │
        ▼
   [Masker]  ←── config/release-github-v1/model/masker/
   • DeepLab v2/v3 encoder + multi-task decoder
   • Outputs: soft mask (H×W float, sigmoid in [0,1])
        │
        ▼
   Binarise mask (threshold = 0.5)
        │
        ▼
   [Painter]  ←── path set in masker opts.yaml
   • GauGAN SPADE-based generator
   • Input: (masked image, binary mask)
   • Output: 1×3×640×640 tensor in [−1, +1]
        │
        ▼
   Convert to 640×640 RGB PIL Image → save as PNG
```

---

## Input requirements

| Property | Value |
|----------|-------|
| Format | JPEG, PNG (RGBA converted to RGB automatically) |
| Minimum size | Any; resized to 640px on smallest side then centre-cropped |
| Output size | 640 × 640 pixels |
| Colour mode | RGB (3 channels) |
| Normalisation | [0,255] uint8 → [−1, +1] float32 |

---

## Running via apply_events.py

```powershell
# CPU inference on a folder of images
.\venvs\cgan\Scripts\python apply_events.py `
    -i data/raw_web `
    -o results/apply_output `
    -r config/release-github-v1/model/masker `
    --save_masks `
    --overwrite
# DO NOT use --half on CPU (float16 unsupported on Intel integrated graphics)
```

### Output files
`apply_events.py` generates, inside `results/apply_output/<subdir>/`:
- `{stem}_flood_{width}.png` — flooded visualisation (**label: AI-generated flood scenario — not a forecast**)
- `{stem}_wildfire_{width}.png` — wildfire visualisation
- `{stem}_smog_{width}.png` — smog visualisation
- `{stem}_mask_*.png` — binary flood mask (when `--save_masks` is used)
- `command.txt`, `hash.txt` — reproducibility record

### Mask extraction note
`apply_events.py` saves masks via `--save_masks`. The mask is the **binarised** output
(pred > 0.5). To obtain the **raw soft mask** (float probability map), use
`src/infer.py::run_masker()` directly:

```python
from src.infer import run_masker
mask = run_masker("data/raw_web/my_image.jpg")
# mask is numpy HxW float32 in [0,1]
import numpy as np
from PIL import Image
Image.fromarray((mask * 255).astype(np.uint8)).save("results/my_image_softmask.png")
```

---

## Weight file locations

| Model | Path |
|-------|------|
| Masker opts | `config/release-github-v1/model/masker/opts.yaml` |
| Masker checkpoint | `config/release-github-v1/model/masker/checkpoints/latest_ckpt.pth` (~143 MB) |
| Painter opts | `config/release-github-v1/model/painter/opts.yaml` |
| Painter checkpoint | `config/release-github-v1/model/painter/checkpoints/latest_ckpt.pth` (~724 MB) |

The Masker `opts.yaml` must reference the Painter path. The release weights are
pre-configured; do not move or rename the `config/` directory.

---

## src/infer.py API

```python
from src.infer import run_masker, run_painter

# Returns numpy HxW float32 in [0,1]
mask = run_masker("path/to/image.jpg")

# Returns PIL Image RGB 640x640
flooded = run_painter("path/to/image.jpg", mask)
flooded.save("results/flooded.png")
```

Both functions:
- Load the Trainer **lazily on first call** and cache it (`@lru_cache`).
- Run on **CPU only** (no --half, no CUDA).
- Use threshold = 0.5 for binarisation inside `run_painter`.

---

## Compatibility patches applied (see docs/COMPAT_LOG.md for diffs)

| Issue | Patch |
|-------|-------|
| `torch==1.7.0` → not available as CPU wheel on Windows/Python 3.11 | Use `torch==2.2.2+cpu` |
| `comet_ml` required at top-level import in `apply_events.py` | Stubbed in `src/infer.py` before importing climategan |
| `omegaconf==1.4.1` Python 3.11 compatibility | See COMPAT_LOG |
| `DataLoader num_workers` on Windows | Patched to 0 if multiprocessing spawn issues arise |
| `--half` flag | Never used (CPU inference) |
| `eval_masker.py` CUDA hardcode | Not run directly; replaced by `src/evaluate.py` |

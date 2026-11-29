# Compatibility Log

Record of all compatibility changes made to run ClimateGAN on Windows 11, Python 3.11, CPU-only.
No retraining; inference only.

> Format: each entry has File, Problem, Fix, Why.

---

## Entry 001 — PyTorch & Torchvision Wheels

- **File:** `requirements-3.8.2.txt`, `requirements-any.txt`
- **Problem:** `torch==1.7.0` and `torch==1.7.1` have no CPU-only Windows wheel for Python 3.11 on PyPI.
- **Fix:** Installed `torch==2.2.2+cpu` and `torchvision==0.17.2+cpu` from `https://download.pytorch.org/whl/cpu`.
- **Why:** No discrete NVIDIA GPU is present (Intel UHD 620 integrated graphics). PyTorch 2.2.2 supports CPU execution and loads the authors' pretrained `.pth` checkpoints directly via `torch.load`.

---

## Entry 002 — NumPy & Pandas Version Alignment

- **File:** Virtual environment dependencies
- **Problem:** Pip installed NumPy 2.4.6 by default. PyTorch 2.2.2 was built against NumPy 1.x and failed with `UserWarning: Failed to initialize NumPy: _ARRAY_API not found`. Furthermore, Pandas 3.x failed with `ImportError: Please upgrade numpy to >= 2.0.2 to use this pandas version`.
- **Fix:** Pinned `numpy==1.26.4` and `pandas<3` (`pandas==2.3.3`).
- **Why:** Restores standard NumPy 1.x C-API compatibility across PyTorch 2.2, OpenCV, and Pandas.

---

## Entry 003 — Kornia Version Compatibility

- **File:** `requirements-any.txt`, `climategan/fire.py`
- **Problem:** Default `kornia 0.9.2` requires PyTorch >= 2.5 (`torch.uint16`), causing `AttributeError: module 'torch' has no attribute 'uint16'` on PyTorch 2.2.
- **Fix:** Installed `kornia==0.6.8` (matches original 0.5.x-0.6.x API).
- **Why:** Compatible with PyTorch 2.2 while preserving the required `filter2d` and `get_gaussian_kernel2d` methods.

---

## Entry 004 — Comet.ml Stub in src/infer.py

- **File:** `src/infer.py`
- **Problem:** `climategan/trainer.py` imports `from comet_ml import ExistingExperiment, Experiment` at module top-level. Fails without an external Comet account/API key.
- **Fix:** In `src/infer.py`, injected stub classes for `Experiment` and `ExistingExperiment` into `sys.modules["comet_ml"]` if `comet_ml` is not installed or configured.
- **Why:** Per university project requirements, Comet logging is optional and inference must run cleanly offline.

---

## Entry 005 — CPU Fallback for Hardcoded `.cuda()` Calls

- **File:** `src/infer.py` (runtime patch)
- **Problem:** Authors' code in `climategan/masker.py` and `climategan/generator.py` contains direct `.cuda()` calls (e.g. `MaskSpadeDecoder(...).cuda()`), which raise `AssertionError: Torch not compiled with CUDA enabled` on CPU.
- **Fix:** In `src/infer.py`, redirected `torch.nn.Module.cuda` and `torch.Tensor.cuda` to `.to('cpu')`, and set `torch.load` default `map_location='cpu'`.
- **Why:** Enables running full Masker and Painter inference on CPU without editing or corrupting the authors' original model code.

---

## Entry 006 — Config Path Directory Junction

- **File:** `config/`
- **Problem:** Masker `opts.yaml` specifies paths relative to `$PWD`:
  - `load_paths.m: config/model/masker/checkpoints/latest_ckpt.pth`
  - `val.val_painter: config/model/painter/checkpoints/latest_ckpt.pth`
  Whereas extracted weights were placed in `config/release-github-v1/model/`.
- **Fix:** Created an NTFS Directory Junction from `config\model` to `config\release-github-v1\model`:
  `cmd /c mklink /J config\model config\release-github-v1\model`
- **Why:** Cleanly resolves weight checkpoint paths for both `apply_events.py` and custom scripts without altering the authors' YAML configurations.

---

## Entry 007 — PyArrow & Streamlit `width` API Compatibility

- **File:** `requirements-lock.txt`, `app.py`
- **Problem:** `pyarrow 26.x` requires `numpy>=2.0`, causing `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` when calling `st.dataframe()`. Additionally, Streamlit `1.67.0` deprecated `use_container_width=True`.
- **Fix:** Downgraded to `pyarrow==15.0.2` (`pip install "pyarrow<16"`) and replaced all `use_container_width=True` calls in `app.py` with `width="stretch"`.
- **Why:** Keeps NumPy 1.26.4 working with PyTorch 2.2 while restoring error-free interactive DataFrame rendering in Streamlit.

---

## Entry 008 — EXIF Orientation & 640×640 Centre-Crop Spatial Alignment

- **File:** `src/fetch_commons.py`, `src/infer.py`, `src/evaluate.py`, `app.py`
- **Problem:** `skimage.io.imread` ignores JPEG EXIF `Orientation` tags (causing portrait street images to rotate sideways), and comparing `640×640` centre-cropped Masker outputs directly against uncropped full-resolution inputs/masks caused spatial stretching mismatches.
- **Fix:** Added `PIL.ImageOps.exif_transpose()` in `fetch_commons.py` and `infer.py`, added `preprocess_image_pil()` and `preprocess_mask_array()` (nearest-neighbour for masks, matching `eval_masker.crop_and_resize`), and aligned `evaluate.py` and `app.py` to operate in the exact `640×640` centre-cropped coordinate frame.
- **Why:** Ensures every pixel in `Input | Pred Mask | GT Mask` and `Input | Mask | Flooded` corresponds identically across non-square inputs.

"""
Phase 3 — Masker + Painter inference wrappers.

Provides two clean functions usable from other scripts and the Streamlit demo:

    run_masker(image_path) -> mask (numpy HxW float32 in [0,1])
    run_painter(image_path, mask) -> PIL.Image (RGB, 640x640)

Both run on CPU (no --half). Weights loaded lazily and cached.
"""

import sys
import warnings
from pathlib import Path
from functools import lru_cache

import numpy as np
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Suppress optional comet_ml import in apply_events / trainer
# ---------------------------------------------------------------------------
# comet_ml is optional in our setup; stub it out if not installed.
try:
    import comet_ml  # noqa: F401
except ImportError:
    import types
    _stub = types.ModuleType("comet_ml")

    class _FakeExp:
        def __init__(self, *a, **kw): pass
        def __getattr__(self, name): return lambda *a, **kw: None

    _stub.Experiment = _FakeExp
    _stub.ExistingExperiment = _FakeExp
    sys.modules["comet_ml"] = _stub
    warnings.warn("comet_ml not installed; using stub (logging disabled).")

import torch
# CPU fallback monkey patches for non-CUDA environments
torch.nn.Module.cuda = lambda self, *a, **kw: self.to(torch.device("cpu"))
torch.Tensor.cuda = lambda self, *a, **kw: self.to(torch.device("cpu"))
_orig_torch_load = torch.load
def _cpu_torch_load(*a, **kw):
    if "map_location" not in kw:
        kw["map_location"] = torch.device("cpu")
    return _orig_torch_load(*a, **kw)
torch.load = _cpu_torch_load
from skimage.transform import resize as ski_resize

# Root of the project
REPO_ROOT = Path(__file__).resolve().parent.parent
MASKER_PATH = REPO_ROOT / "config" / "release-github-v1" / "model" / "masker"
PAINTER_PATH = REPO_ROOT / "config" / "release-github-v1" / "model" / "painter"

TARGET_SIZE = 640
BINARIZE_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_device():
    return torch.device("cpu")


@lru_cache(maxsize=1)
def _load_trainer():
    """Load and cache the Trainer (loads both Masker + Painter weights)."""
    # Must add repo root to path so climategan package is importable
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from climategan.trainer import Trainer  # noqa

    device = _get_device()
    torch.set_grad_enabled(False)
    print(f"[infer] Loading trainer from {MASKER_PATH} on {device} ...")
    trainer = Trainer.resume_from_path(
        str(MASKER_PATH),
        setup=True,
        inference=True,
        new_exp=None,
        device=device,
    )
    trainer.G.eval()
    print("[infer] Trainer loaded.")
    return trainer


def preprocess_image_pil(image_path: str | Path, target_size: int = TARGET_SIZE) -> Image.Image:
    """
    EXIF-correct, resize smallest side to target_size, and centre-crop to target_size×target_size.
    Matches eval_masker.crop_and_resize / apply_events preprocessing exactly.
    """
    img = ImageOps.exif_transpose(Image.open(str(image_path))).convert("RGB")
    w, h = img.size
    if h < w:
        new_h, new_w = target_size, int(round(target_size * w / h))
    else:
        new_h, new_w = int(round(target_size * h / w)), target_size
    img_r = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - target_size) // 2
    top = (new_h - target_size) // 2
    return img_r.crop((left, top, left + target_size, top + target_size))


def preprocess_mask_array(mask_path: str | Path, target_size: int = TARGET_SIZE) -> np.ndarray:
    """
    Load a ground-truth binary mask PNG, apply identical EXIF + smallest-side-640 + centre-crop
    with nearest-neighbour interpolation (order=0) so it aligns pixel-for-pixel with Masker output.
    Returns float32 array of shape (target_size, target_size) in {0.0, 1.0}.
    """
    mask = ImageOps.exif_transpose(Image.open(str(mask_path))).convert("L")
    w, h = mask.size
    if h < w:
        new_h, new_w = target_size, int(round(target_size * w / h))
    else:
        new_h, new_w = int(round(target_size * h / w)), target_size
    mask_r = mask.resize((new_w, new_h), Image.Resampling.NEAREST)
    left = (new_w - target_size) // 2
    top = (new_h - target_size) // 2
    mask_c = mask_r.crop((left, top, left + target_size, top + target_size))
    arr = np.array(mask_c)
    return (arr > 127).astype(np.float32)


def _read_and_preprocess(image_path: str | Path) -> np.ndarray:
    """
    Read an image (with EXIF orientation correction) and return a float32 numpy array
    in [-1, 1] of shape (TARGET_SIZE, TARGET_SIZE, 3).
    """
    img_c = preprocess_image_pil(image_path, target_size=TARGET_SIZE)
    img_f = np.asarray(img_c, dtype=np.float32) / 255.0
    return (img_f - 0.5) * 2.0


def _np_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """HxWxC float32 in [-1,1] → 1×C×H×W tensor on CPU."""
    t = torch.from_numpy(arr.transpose(2, 0, 1))   # CHW
    return t.unsqueeze(0).to(torch.float32)


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """1×C×H×W tensor in [-1,1] → RGB PIL Image."""
    arr = t.squeeze(0).cpu().permute(1, 2, 0).numpy()   # HWC
    arr = ((arr + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_masker(image_path: str | Path) -> np.ndarray:
    """
    Run the Masker on a single image.

    Parameters
    ----------
    image_path : str or Path
        Path to any JPEG/PNG street image.

    Returns
    -------
    mask : np.ndarray  shape (640, 640), float32 in [0, 1]
        Soft flood-probability mask. Threshold at 0.5 for binary use.
    """
    trainer = _load_trainer()
    img_np = _read_and_preprocess(image_path)
    x = _np_to_tensor(img_np).to(_get_device())
    with torch.no_grad():
        raw_mask = trainer.G.mask(x=x)   # returns tensor, possibly (1,1,H,W)
    mask = raw_mask.squeeze().cpu().numpy().astype(np.float32)
    # Apply sigmoid if not already in [0,1]
    if mask.min() < -0.1 or mask.max() > 1.1:
        mask = torch.sigmoid(torch.from_numpy(mask)).numpy()
    mask = mask.clip(0.0, 1.0)
    return mask


def run_painter(image_path: str | Path, mask: np.ndarray) -> Image.Image:
    """
    Run the Painter on a single image given a predicted mask.

    Parameters
    ----------
    image_path : str or Path
        Original input image (same one used for run_masker).
    mask : np.ndarray  shape (H, W), float32 in [0, 1]
        Soft or hard mask from run_masker (will be binarised at 0.5 internally).

    Returns
    -------
    PIL.Image : RGB flooded visualisation, 640×640.
    """
    trainer = _load_trainer()
    img_np = _read_and_preprocess(image_path)
    x = _np_to_tensor(img_np).to(_get_device())

    # Resize mask to 640×640 if needed, binarise
    if mask.shape != (TARGET_SIZE, TARGET_SIZE):
        mask_r = ski_resize(
            mask, (TARGET_SIZE, TARGET_SIZE), order=0, preserve_range=True
        ).astype(np.float32)
    else:
        mask_r = mask

    m_bin = torch.from_numpy((mask_r > BINARIZE_THRESHOLD).astype(np.float32))
    m_bin = m_bin.unsqueeze(0).unsqueeze(0).to(_get_device())   # 1×1×H×W

    with torch.no_grad():
        flooded = trainer.G.paint(m_bin, x)   # 1×3×H×W in [-1,1]

    return _tensor_to_pil(flooded)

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
from PIL import Image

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
from skimage.color import rgba2rgb
import skimage.io as skio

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


def _read_and_preprocess(image_path: str | Path) -> np.ndarray:
    """
    Read an image and return a float32 numpy array in [-1, 1] of shape (H, W, 3).
    Resizes smallest side to TARGET_SIZE then centre-crops to TARGET_SIZE×TARGET_SIZE.
    """
    img = skio.imread(str(image_path))
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        img = np.uint8(rgba2rgb(img) * 255)

    # resize keeping aspect ratio
    h, w = img.shape[:2]
    if h < w:
        new_h, new_w = TARGET_SIZE, int(TARGET_SIZE * w / h)
    else:
        new_h, new_w = int(TARGET_SIZE * h / w), TARGET_SIZE

    img_r = ski_resize(img, (new_h, new_w), preserve_range=True, anti_aliasing=True)
    img_r = img_r.astype(np.uint8)

    # centre crop
    H, W = img_r.shape[:2]
    top = (H - TARGET_SIZE) // 2
    left = (W - TARGET_SIZE) // 2
    img_c = img_r[top:top + TARGET_SIZE, left:left + TARGET_SIZE]

    # scale to [0,1] then [-1,1]
    img_f = img_c.astype(np.float32) / 255.0
    img_norm = (img_f - 0.5) * 2.0
    return img_norm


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

"""
Phase 4 — Binary mask metrics
Computes IoU, precision, recall for binary flood masks.

Conventions:
- pred : np.ndarray of any dtype, thresholded to binary at `threshold`.
- ref  : np.ndarray of any dtype, expected already binary {0,1} or bool.
- Both arrays may be any size; pred is resized to match ref using nearest-neighbour.
- Empty-mask convention:
    * If ref is all-zero (no flood pixels) AND pred is all-zero → IoU = 1.0,
      precision = 1.0, recall = 1.0  (perfect empty prediction).
    * If ref is all-zero but pred is non-zero → IoU = 0.0, precision = 0.0,
      recall = 1.0  (false alarms on empty ground truth).
    * If ref is non-zero but pred is all-zero → IoU = 0.0, precision = 1.0,
      recall = 0.0  (missed all positive pixels).
    These conventions are documented here and checked in tests/test_metrics.py.
"""

import numpy as np
from skimage.transform import resize as ski_resize


def _to_binary(arr: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Return boolean array: True where arr > threshold."""
    return arr.astype(np.float32) > threshold


def _resize_pred(pred: np.ndarray, ref_shape: tuple) -> np.ndarray:
    """
    Resize pred (HxW float) to ref_shape using nearest-neighbour interpolation
    so that pixel class assignments are preserved, then re-binarise.
    """
    if pred.shape == ref_shape:
        return pred
    resized = ski_resize(
        pred.astype(np.float32),
        ref_shape,
        order=0,                 # nearest-neighbour
        preserve_range=True,
        anti_aliasing=False,
    )
    return resized


def compute_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Compute IoU, precision, recall between pred and ref binary masks.

    Parameters
    ----------
    pred : np.ndarray  HxW float in [0,1] (soft mask) or already binary
    ref  : np.ndarray  HxW binary {0,1} ground-truth mask
    threshold : float  binarisation threshold applied to pred (default 0.5)

    Returns
    -------
    dict with keys: iou, precision, recall, tp, fp, fn, tn
    """
    if pred.ndim != 2 or ref.ndim != 2:
        raise ValueError(
            f"Expected 2-D arrays; got pred.shape={pred.shape}, ref.shape={ref.shape}"
        )

    # 1. Resize pred to ref's spatial resolution
    pred_r = _resize_pred(pred, ref.shape[:2])

    # 2. Binarise
    p = _to_binary(pred_r, threshold)
    g = ref.astype(bool)

    # 3. Confusion counts
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    tn = int(np.logical_and(~p, ~g).sum())

    # 4. Metrics with empty-mask conventions (documented in module docstring)
    if g.sum() == 0 and p.sum() == 0:
        iou = 1.0
        precision = 1.0
        recall = 1.0
    elif g.sum() == 0:
        iou = 0.0
        precision = 0.0
        recall = 1.0
    elif p.sum() == 0:
        iou = 0.0
        precision = 1.0
        recall = 0.0
    else:
        union = tp + fp + fn
        iou = tp / union if union > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "iou": round(iou, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def batch_metrics(
    preds: list,
    refs: list,
    threshold: float = 0.5,
) -> list:
    """
    Compute metrics for a list of (pred, ref) pairs.

    Returns list of dicts (same as compute_metrics).
    """
    if len(preds) != len(refs):
        raise ValueError("preds and refs must have the same length.")
    return [compute_metrics(p, r, threshold) for p, r in zip(preds, refs)]

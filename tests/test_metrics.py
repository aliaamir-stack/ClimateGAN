"""
Phase 4 — Unit tests for src/metrics.py using TOY masks with known answers.

These tests use SYNTHETIC numpy arrays created inside the test.
They verify correctness of the metric code ONLY.
They are NEVER reported as real results.

Run:
    pytest tests/test_metrics.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Make sure src/ is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metrics import compute_metrics


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def make_mask(h, w, fill=False):
    """Return an HxW float32 array, all 1.0 (fill=True) or all 0.0."""
    return np.ones((h, w), dtype=np.float32) if fill else np.zeros((h, w), dtype=np.float32)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPerfectMatch:
    """Pred == Ref → IoU = 1.0, precision = 1.0, recall = 1.0."""

    def test_all_positive(self):
        ref = make_mask(4, 4, fill=True)
        pred = make_mask(4, 4, fill=True)
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)

    def test_half_positive(self):
        ref = np.zeros((4, 4), dtype=np.float32)
        ref[2:, :] = 1.0
        pred = ref.copy()
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)


class TestDisjoint:
    """Pred and ref do not overlap at all → IoU = 0.0."""

    def test_disjoint_halves(self):
        # ref = top half, pred = bottom half
        ref = np.zeros((4, 4), dtype=np.float32)
        ref[:2, :] = 1.0
        pred = np.zeros((4, 4), dtype=np.float32)
        pred[2:, :] = 1.0
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(0.0)
        assert m["precision"] == pytest.approx(0.0)
        assert m["recall"] == pytest.approx(0.0)


class TestHalfOverlap:
    """Pred covers ref + equal-sized extra area → IoU = 1/3."""

    def test_half_overlap(self):
        # ref occupies columns 0-1 (8 pixels in 4x4)
        # pred occupies columns 0-3 (all 16 pixels)
        ref = np.zeros((4, 4), dtype=np.float32)
        ref[:, :2] = 1.0   # 8 positive pixels
        pred = make_mask(4, 4, fill=True)   # all 16 positive
        # tp=8, fp=8, fn=0 → iou=8/(8+8+0)=0.5
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(8 / 16, rel=1e-5)
        assert m["recall"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(8 / 16, rel=1e-5)


class TestEmptyMasks:
    """Test all three empty-mask conventions from module docstring."""

    def test_both_empty(self):
        """Both pred and ref empty → perfect score by convention."""
        ref = make_mask(4, 4, fill=False)
        pred = make_mask(4, 4, fill=False)
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["recall"] == pytest.approx(1.0)

    def test_ref_empty_pred_nonempty(self):
        """Ref empty, pred non-empty → false alarms → iou=0, precision=0."""
        ref = make_mask(4, 4, fill=False)
        pred = make_mask(4, 4, fill=True)
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(0.0)
        assert m["precision"] == pytest.approx(0.0)
        assert m["recall"] == pytest.approx(1.0)

    def test_ref_nonempty_pred_empty(self):
        """Ref non-empty, pred empty → missed all → iou=0, recall=0."""
        ref = make_mask(4, 4, fill=True)
        pred = make_mask(4, 4, fill=False)
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(0.0)
        assert m["recall"] == pytest.approx(0.0)
        assert m["precision"] == pytest.approx(1.0)


class TestResizing:
    """Pred with different shape should be resized to ref shape first."""

    def test_upscale_perfect_match(self):
        ref = make_mask(8, 8, fill=True)
        pred = make_mask(4, 4, fill=True)   # smaller, same content
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(1.0)

    def test_downscale_perfect_match(self):
        ref = make_mask(4, 4, fill=True)
        pred = make_mask(8, 8, fill=True)   # larger, same content
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(1.0)


class TestThreshold:
    """Test that threshold parameter works correctly."""

    def test_soft_mask_above_threshold(self):
        ref = make_mask(4, 4, fill=True)
        pred = np.full((4, 4), 0.8, dtype=np.float32)  # all > 0.5
        m = compute_metrics(pred, ref, threshold=0.5)
        assert m["iou"] == pytest.approx(1.0)

    def test_soft_mask_below_threshold(self):
        ref = make_mask(4, 4, fill=True)
        pred = np.full((4, 4), 0.3, dtype=np.float32)  # all < 0.5
        m = compute_metrics(pred, ref, threshold=0.5)
        assert m["iou"] == pytest.approx(0.0)
        assert m["recall"] == pytest.approx(0.0)

    def test_custom_threshold(self):
        ref = make_mask(4, 4, fill=True)
        pred = np.full((4, 4), 0.3, dtype=np.float32)
        # At threshold 0.2, 0.3 > 0.2 → all positive
        m = compute_metrics(pred, ref, threshold=0.2)
        assert m["iou"] == pytest.approx(1.0)


class TestKnownValues:
    """Manually computed ground-truth cases."""

    def test_quarter_overlap(self):
        # 4x4 grid: ref = top-left 2x2, pred = bottom-right 2x2
        # tp=0, fp=4, fn=4 → iou=0
        ref = np.zeros((4, 4), dtype=np.float32)
        ref[:2, :2] = 1.0
        pred = np.zeros((4, 4), dtype=np.float32)
        pred[2:, 2:] = 1.0
        m = compute_metrics(pred, ref)
        assert m["iou"] == pytest.approx(0.0)
        assert m["tp"] == 0
        assert m["fp"] == 4
        assert m["fn"] == 4

    def test_exact_tp_fp_fn(self):
        # ref: rows 0-1 all positive (8 px)
        # pred: rows 1-2 all positive (8 px)
        # overlap: row 1 (4 px) → tp=4, fp=4, fn=4
        ref = np.zeros((4, 4), dtype=np.float32)
        ref[:2, :] = 1.0
        pred = np.zeros((4, 4), dtype=np.float32)
        pred[1:3, :] = 1.0
        m = compute_metrics(pred, ref)
        assert m["tp"] == 4
        assert m["fp"] == 4
        assert m["fn"] == 4
        expected_iou = 4 / (4 + 4 + 4)
        assert m["iou"] == pytest.approx(expected_iou, rel=1e-5)

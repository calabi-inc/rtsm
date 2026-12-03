"""The packaged depth-spread limit (filters.depth.sigma_max_m): what the mask filter lets through and what it drops.

The limit is the deepest mask, along the view, that the filter admits (90th minus 10th percentile of the mask's depth).
At the old 0.50 m it dropped furniture seen at an angle; these tests pin the intent of the packaged value, not the number.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rtsm.cfg import load_config
from rtsm.cfg.tuning import explain_tuning
from rtsm.utils.mask_staging import run_heuristics

H, W = 120, 160
Y0, Y1, X0, X1 = 30, 90, 20, 140          # one 60 x 120 px mask, well over filters.min_area_px


def _mask():
    ann = torch.zeros(1, H, W, dtype=torch.bool)
    ann[0, Y0:Y1, X0:X1] = True
    return ann


def _slanted(near_m: float, far_m: float) -> np.ndarray:
    """A surface seen at an angle: depth grows evenly from the left edge of the mask to the right."""
    depth = np.full((H, W), 3.0, dtype=np.float32)
    depth[Y0:Y1, X0:X1] = np.linspace(near_m, far_m, X1 - X0, dtype=np.float32)[None, :]
    return depth


def _straddling(object_m: float, background_m: float) -> np.ndarray:
    """A mask that leaks: its left half lies on an object, its right half on what is behind it."""
    depth = np.full((H, W), background_m, dtype=np.float32)
    depth[Y0:Y1, X0:(X0 + X1) // 2] = object_m
    return depth


def _run(depth, *set_values):
    cfg = load_config("rtsm.yaml", set_values=["diagnostics.track_drops=true", *set_values])
    kept, stats, diag = run_heuristics(_mask(), depth, cfg)
    return kept, stats, diag


def test_a_compact_object_passes():
    kept, stats, diag = _run(_slanted(2.0, 2.2))
    assert len(kept) == 1 and diag.dropped_depth_spread == 0
    assert stats[0].depth_spread == pytest.approx(0.16, abs=0.02)


@pytest.mark.parametrize("near_m, far_m", [(2.0, 3.0), (2.0, 3.6), (4.0, 5.6)])
def test_furniture_seen_at_an_angle_passes(near_m, far_m):
    """A desk or a sofa seen along its length spans 1 to 1.6 m of depth; its spread is 0.8 to 1.3 m."""
    kept, stats, diag = _run(_slanted(near_m, far_m))
    assert len(kept) == 1 and diag.dropped_depth_spread == 0, stats
    assert 0.5 < stats[0].depth_spread < 1.5


def test_a_mask_that_straddles_an_object_and_the_far_background_is_dropped():
    kept, _, diag = _run(_straddling(1.5, 6.0))
    assert kept == [] and diag.dropped_depth_spread == 1
    drop = diag.drop_details[0]
    assert drop["reason"] == "depth_spread" and drop["depth_spread"] == pytest.approx(4.5, abs=0.01)
    assert drop["depth_spread_max"] == pytest.approx(load_config("rtsm.yaml")["filters"]["depth"]["sigma_max_m"])


def test_the_limit_is_still_a_setting():
    """A scene of small objects on a cluttered background can take the old, tighter limit back with --set."""
    kept, _, diag = _run(_slanted(2.0, 3.6), "filters.depth.sigma_max_m=0.5")
    assert kept == [] and diag.dropped_depth_spread == 1
    kept, _, diag = _run(_straddling(1.5, 6.0), "filters.depth.sigma_max_m=10")
    assert len(kept) == 1 and diag.dropped_depth_spread == 0


@pytest.mark.parametrize("symptom", ["missing", "pollution"])
def test_the_tuning_guide_lists_the_limit_for_both_of_its_effects(symptom):
    """Too tight it loses objects, too loose it lets leaking masks in: the guide names it under both symptoms."""
    assert "filters.depth.sigma_max_m =" in explain_tuning(load_config("rtsm.yaml"), symptom)

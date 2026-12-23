"""The packaged depth-spread weight of the top-K score (staging.w_depth_spread): who gets one of the K places.

The mask filter's limit (filters.depth.sigma_max_m) decides which mask spans too much depth. At 0.0 the score does not
judge the spread a second time: a furniture-sized mask that passed the filter is not ranked behind flat patches for its
depth alone. At the old -0.5 it scored half a point under them and lost its place whenever there were more candidates
than places. These tests pin that intent of the packaged value, and that the penalty is still a setting.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rtsm.cfg import load_config
from rtsm.core.pipeline import Pipeline
from rtsm.io.ingest_queue import IngestQueue
from rtsm.utils.mask_staging import MaskStats, run_heuristics

H, W = 480, 640
PATCH = 60                                 # flat patches of 60 x 60 px
SOFA = (300, 420, 100, 340)                # y0, y1, x0, x1: 120 x 240 px, a sofa seen along its length


def _pipe(*set_values):
    cfg = load_config("rtsm.yaml", set_values=list(set_values))
    pipe = Pipeline(cfg=cfg, segmenter=None, clip=None, working_mem=None, proximity_index=None, associator=None,
                    ingest_gate=None, ingest_q=IngestQueue(), sweep_cache=None)
    return pipe, cfg


def _scene(n_patches: int):
    """n flat patches at 3 m and one surface that runs from 2.0 m to 3.6 m of depth, none touching another."""
    ann = torch.zeros(n_patches + 1, H, W, dtype=torch.bool)
    depth = np.full((H, W), 3.0, dtype=np.float32)
    for i in range(n_patches):
        y0, x0 = 10 + 80 * (i // 8), 10 + 78 * (i % 8)          # eight to a row, 78 px apart
        ann[i, y0:y0 + PATCH, x0:x0 + PATCH] = True
    y0, y1, x0, x1 = SOFA
    ann[n_patches, y0:y1, x0:x1] = True
    depth[y0:y1, x0:x1] = np.linspace(2.0, 3.6, x1 - x0, dtype=np.float32)[None, :]
    return ann, depth


def _select(*set_values):
    """One candidate more than there are places, through the mask filter and then the top-K selection."""
    pipe, cfg = _pipe(*set_values)
    k = int(cfg["staging"]["topk_preclip"])
    assert k <= 16, "the scene lays out at most sixteen patches"
    ann, depth = _scene(k)
    kept, stats, diag = run_heuristics(ann, depth, cfg)
    assert len(kept) == k + 1 and diag.dropped_depth_spread == 0, "the filter lets all of them through"
    final = pipe._score_and_select(kept, stats, frame_hw=(H, W))
    sofa = max(stats, key=lambda s: s.area_px)
    entry = {e.mask_idx: e for e in pipe._last_scoring_trace.entries}[sofa.idx]
    return final, sofa, entry, k


def test_depth_spread_alone_does_not_change_the_priority():
    """Two candidates that differ only in their depth spread get the same score."""
    pipe, _ = _pipe()

    def stats(idx, x0, spread):
        return MaskStats(idx=idx, area_px=PATCH * PATCH, bbox=(x0, 100, x0 + PATCH, 100 + PATCH),
                         coverage=PATCH * PATCH / (H * W), border_fraction=0.0, depth_valid=1.0, depth_p50=3.0,
                         depth_spread=spread, centroid_px=(x0 + PATCH / 2.0, 100 + PATCH / 2.0))

    both = [stats(0, 50, 0.05), stats(1, 300, 1.0)]
    final = pipe._score_and_select([torch.zeros(H, W, dtype=torch.bool) for _ in both], both, frame_hw=(H, W))
    priority = {c.stats.idx: c.priority for c in final}
    assert priority[1] == pytest.approx(priority[0])


def test_a_furniture_sized_mask_keeps_its_place_among_flat_patches():
    """The deep mask that passed the filter is not the one left out when the places run short."""
    final, sofa, entry, k = _select()
    assert sofa.depth_spread == pytest.approx(1.28, abs=0.05)
    assert len(final) == k and entry.selected_topk and entry.dropped_by is None


def test_the_penalty_is_still_a_setting():
    """The ranking of release 0.3.1 is one setting away: the same mask then loses its place to the flat patches."""
    final, _, entry, k = _select("staging.w_depth_spread=-0.5")
    assert len(final) == k and not entry.selected_topk and entry.dropped_by == "topk"


def test_the_filter_still_decides_what_is_too_deep():
    """The weight does not open the filter: a mask that leaks onto the far background is dropped before the score."""
    cfg = load_config("rtsm.yaml")
    y0, y1, x0, x1 = SOFA
    ann = torch.zeros(1, H, W, dtype=torch.bool)
    ann[0, y0:y1, x0:x1] = True
    depth = np.full((H, W), 6.0, dtype=np.float32)
    depth[y0:y1, x0:(x0 + x1) // 2] = 1.5                       # left half on an object, right half on what is behind it
    kept, _, diag = run_heuristics(ann, depth, cfg)
    assert kept == [] and diag.dropped_depth_spread == 1

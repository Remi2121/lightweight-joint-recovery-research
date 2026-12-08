"""
Compute-selective missing-joint recovery -- the actual research contribution.

The baseline in recovery_baseline.py fixes every missing joint the same
way: a straight-line (linear) guess between the nearest frames where
that joint was visible. That's fine for a joint missing for just a
frame or two, but gets unreliable for a long gap (e.g. an arm swinging
while occluded for 20+ frames) -- a straight line can't follow real
motion.

This module adds one extra, more expensive fix -- mirroring the
symmetric joint's position across the body's own vertical (spine) axis
for that frame -- but only uses it where it actually earns its keep: a
joint missing for a long run of frames, AND its left/right counterpart
(and the spine reference joints) visible during that same run. Short
gaps, and long gaps with no usable counterpart, just keep the cheap
linear guess already computed by the baseline. This selectivity -- only
paying for the extra mirror computation where it's worth it -- is the
point of the research.
"""

import numpy as np
import torch

from src.skeleton_layout import LEFT_RIGHT_PAIRS_MAP, CENTER_JOINTS, SPINE_REF
from src.recovery_baseline import recover_temporal_interpolation

LONG_GAP_FRAMES = 5  # a run shorter than this always just keeps the linear-interpolation fix


def _missing_runs(column_mask):
    """column_mask: (T,) bool. Returns list of (start, end_exclusive) for each contiguous True run."""
    runs = []
    t, T = 0, len(column_mask)
    while t < T:
        if column_mask[t]:
            start = t
            while t < T and column_mask[t]:
                t += 1
            runs.append((start, t))
        else:
            t += 1
    return runs


def _mirror_estimate(clip, frame, mirror_joint):
    """
    Reflect the mirror joint's position at `frame` across the body's own
    vertical (spine) axis for that frame: x is the left-right coordinate
    for this skeleton layout, so only x flips (2*spine_x - partner_x);
    y (height) and z (depth) are shared between left and right at a
    given pose and are copied from the partner as-is.
    """
    spine_base, spine_shoulder = SPINE_REF
    spine_x = (clip[0, frame, spine_base] + clip[0, frame, spine_shoulder]) / 2.0
    partner = clip[:, frame, mirror_joint]
    return np.array([2 * spine_x - partner[0], partner[1], partner[2]])


def recover_selective(clip, mask, long_gap_frames=LONG_GAP_FRAMES):
    """
    clip: (C, T, V) tensor/array, zeroed at missing entries
    mask: (T, V) bool, True = missing
    Returns (recovered_clip, stats) -- stats counts how many missing
    joint-frames were fixed by each method, the evidence for the
    compute savings this research targets (most stay "interpolated",
    cheap; only the long, mirror-recoverable gaps become "mirrored").
    """
    is_tensor = torch.is_tensor(clip)
    arr = clip.detach().cpu().numpy().copy() if is_tensor else clip.copy()
    T, V = mask.shape

    # Start from the cheap fix everywhere -- already handles every
    # missing joint-frame, including the ones we'll improve on below.
    recovered = recover_temporal_interpolation(arr, mask)

    stats = {"interpolated": int(mask.sum()), "mirrored": 0}

    for v in range(V):
        if v in CENTER_JOINTS or v not in LEFT_RIGHT_PAIRS_MAP:
            continue
        mirror_v = LEFT_RIGHT_PAIRS_MAP[v]

        for start, end in _missing_runs(mask[:, v]):
            run_len = end - start
            if run_len < long_gap_frames:
                continue  # short gap -- the cheap fix already in `recovered` is good enough

            partner_visible = ~mask[start:end, mirror_v]
            spine_visible = ~mask[start:end, SPINE_REF[0]] & ~mask[start:end, SPINE_REF[1]]
            if not (partner_visible.all() and spine_visible.all()):
                continue  # can't mirror without the partner and the spine axis both visible

            for t in range(start, end):
                recovered[:, t, v] = _mirror_estimate(arr, t, mirror_v)
            stats["mirrored"] += run_len
            stats["interpolated"] -= run_len

    return (torch.from_numpy(recovered).float() if is_tensor else recovered), stats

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

# Anti-phase motion (e.g. gait arm-swing, where one side moves forward while
# the other moves back at the same instant) breaks the plain mirror estimate,
# which blindly copies the partner's y/z. These tune how that's detected.
PRE_GAP_WINDOW = 3       # max frames of own pre-gap history used to judge direction
MIN_MOTION_NORM = 1e-3   # (y,z) displacement below this (torso-length units) = no usable signal
ANTIPHASE_COS_THRESHOLD = -0.3  # cos(own_dir, partner_dir) <= this => classify anti-phase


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


def _own_pre_gap_frames(mask, v, start):
    """Walks backward from just before `start` collecting up to PRE_GAP_WINDOW
    consecutive frames where joint `v` was actually visible. Returns a list
    ordered [closest-to-gap, ..., furthest], or [] if there's no usable
    pre-gap history (gap starts at frame 0, or `v` was already missing
    immediately before this run -- e.g. two missing runs abutting)."""
    prev = start - 1
    if prev < 0 or mask[prev, v]:
        return []
    frames = [prev]
    floor = max(0, prev - (PRE_GAP_WINDOW - 1))
    t = prev
    while t - 1 >= floor and not mask[t - 1, v]:
        t -= 1
        frames.append(t)
    return frames


def _is_antiphase(arr, mask, start, end, v, mirror_v, pre_frames):
    """True if the missing joint's own (y,z) velocity right before the gap
    is clearly opposed to the partner's (y,z) velocity right as the gap
    begins -- the case where plain mirroring (copying the partner's y/z)
    would be wrong, e.g. gait arm-swing. False (not just "unknown") covers
    every case where there isn't enough evidence to say so -- same-phase
    motion, too little motion to judge, or no pre-gap history at all -- so
    the caller can safely fall back to the existing mirror estimate.

    IMPORTANT: this compares velocity at the SAME moment in time (own's
    last transition, ending exactly where the gap starts, vs. the
    partner's first transition, starting exactly where the gap starts) --
    not a net displacement averaged over two differently-sized, unaligned
    windows. An earlier version of this function compared "own's average
    direction over the last few pre-gap frames" against "partner's average
    direction over the WHOLE gap" -- for oscillating motion (like a
    swinging arm), those two windows can each contain their own direction
    reversals, so their averages can disagree even when the two sides are
    genuinely in phase (confirmed by a failing synthetic test). Comparing
    instantaneous velocity at one shared instant avoids that trap -- it
    does not average over time at all.
    """
    if len(pre_frames) < 2:
        return False  # not enough history to form a velocity at all
    if mask[start - 1, mirror_v]:
        return False  # partner not visible at the shared reference frame either

    prev, prev2 = pre_frames[0], pre_frames[1]  # prev = start-1, prev2 = start-2
    own_velocity = arr[1:3, prev, v] - arr[1:3, prev2, v]
    partner_velocity = arr[1:3, start + 1, mirror_v] - arr[1:3, start, mirror_v]

    own_norm = float(np.linalg.norm(own_velocity))
    partner_norm = float(np.linalg.norm(partner_velocity))
    if own_norm < MIN_MOTION_NORM or partner_norm < MIN_MOTION_NORM:
        return False  # too little motion to trust a phase judgment either way

    cos = float(np.dot(own_velocity, partner_velocity)) / (own_norm * partner_norm)
    return cos <= ANTIPHASE_COS_THRESHOLD


def _antiphase_estimate(clip, frame, mirror_joint, own_v, own_rest_frame, partner_rest_frame):
    """
    For anti-phase motion, copying the partner's (y, z) is wrong by
    construction. Instead, assume the two limbs are roughly 180 degrees
    out of phase with similar amplitude: as the partner moves away from
    its position at the gap's first frame, the missing joint is assumed
    to move away from its own last-known (pre-gap) position by the same
    amount, in the opposite direction. x keeps the same lateral
    reflection as the in-phase case -- that part of the original
    estimate was never the problem.
    """
    spine_base, spine_shoulder = SPINE_REF
    spine_x = (clip[0, frame, spine_base] + clip[0, frame, spine_shoulder]) / 2.0
    partner = clip[:, frame, mirror_joint]
    partner_rest = clip[:, partner_rest_frame, mirror_joint]
    own_rest = clip[:, own_rest_frame, own_v]
    x = 2 * spine_x - partner[0]
    yz = own_rest[1:3] - (partner[1:3] - partner_rest[1:3])
    return np.array([x, yz[0], yz[1]])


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

    stats = {
        "interpolated": int(mask.sum()), "mirrored": 0,
        "mirrored_same_phase": 0, "mirrored_anti_phase": 0,
    }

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

            pre_frames = _own_pre_gap_frames(mask, v, start)
            if _is_antiphase(arr, mask, start, end, v, mirror_v, pre_frames):
                # Both "rest" references must be the SAME moment (start-1) --
                # using different frames for own vs. partner introduces a
                # constant offset error equal to the partner's single-frame
                # baseline shift (confirmed by a failing synthetic test).
                own_rest_frame, partner_rest_frame = start - 1, start - 1
                for t in range(start, end):
                    recovered[:, t, v] = _antiphase_estimate(
                        arr, t, mirror_v, v, own_rest_frame, partner_rest_frame)
                stats["mirrored_anti_phase"] += run_len
            else:
                for t in range(start, end):
                    recovered[:, t, v] = _mirror_estimate(arr, t, mirror_v)
                stats["mirrored_same_phase"] += run_len

            stats["mirrored"] += run_len
            stats["interpolated"] -= run_len

    return (torch.from_numpy(recovered).float() if is_tensor else recovered), stats

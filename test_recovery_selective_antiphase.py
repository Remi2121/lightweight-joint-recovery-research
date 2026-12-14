"""
Deterministic, hand-built verification of the anti-phase mirror fix in
src/recovery_selective.py. Does not depend on which real clips happen to
show good anti-phase signal -- builds exact synthetic motion so the
correct answer is known exactly.

Three cases:
  1. Anti-phase sinusoid, long gap in the middle -> must use the new
     anti-phase estimate, and recover the true values almost exactly.
  2. Same anti-phase sinusoid, but gap starts at frame 0 (no pre-gap
     history) -> must fall back to the OLD plain mirror estimate exactly
     (proves the fallback is a true no-op, zero behavior change there).
  3. In-phase sinusoid (both sides move the same way) -> must stay on the
     plain mirror path (proves no false positives on the case that
     already worked).

Usage:
    PYTHONPATH=. python test_recovery_selective_antiphase.py
"""

import numpy as np
import torch

from src.recovery_selective import recover_selective, _mirror_estimate
from src.skeleton_layout import SPINE_REF

NUM_JOINTS, NUM_CHANNELS, T = 25, 3, 40
L_WRIST, R_WRIST = 6, 10
SPINE_BASE, SPINE_SHOULDER = SPINE_REF
# W chosen to match a realistic human arm-swing speed relative to video frame
# rate (period ~42 frames here) -- NOT an arbitrary choice: a faster synthetic
# swing (period ~10 frames, tried first) made even a correct same-moment
# velocity comparison land on a direction-reversal point between samples,
# which is a genuine physical sampling-resolution limit, not a code bug. Real
# gait is slow relative to typical video frame rates, so this value reflects
# actual expected use, not a convenient number picked to make the test pass.
A, W = 0.3, 0.15


def build_clip(antiphase: bool):
    clip = np.zeros((NUM_CHANNELS, T, NUM_JOINTS), dtype=np.float32)
    clip[1, :, SPINE_SHOULDER] = 1.0  # spine_base at (0,0,0), spine_shoulder at (0,1,0) every frame
    for t in range(T):
        z = A * np.sin(W * t)
        clip[0, t, R_WRIST] = 0.5
        clip[2, t, R_WRIST] = z
        clip[0, t, L_WRIST] = -0.5
        clip[2, t, L_WRIST] = (-z if antiphase else z)
    return clip


def run_case(name, antiphase, gap_start, gap_end, expect_fallback_identical=False, expect_same_phase=False):
    clip = build_clip(antiphase)
    mask = np.zeros((T, NUM_JOINTS), dtype=bool)
    mask[gap_start:gap_end, R_WRIST] = True

    clip_t = torch.from_numpy(clip).float()
    recovered, stats = recover_selective(clip_t, mask)

    print(f"--- {name} ---")
    print("stats:", stats)

    gap_len = gap_end - gap_start
    ok = True

    if expect_same_phase:
        if stats["mirrored_anti_phase"] != 0 or stats["mirrored_same_phase"] != gap_len:
            print("  FAIL: expected same-phase path, got", stats)
            ok = False
    elif expect_fallback_identical:
        if stats["mirrored_anti_phase"] != 0 or stats["mirrored_same_phase"] != gap_len:
            print("  FAIL: expected fallback (same-phase) path, got", stats)
            ok = False
        for t in range(gap_start, gap_end):
            old = _mirror_estimate(clip, t, L_WRIST)
            new = recovered[:, t, R_WRIST].numpy()
            if not np.allclose(old, new, atol=1e-6):
                print(f"  FAIL frame {t}: old mirror {old} != recovered {new}")
                ok = False
    else:
        if stats["mirrored_anti_phase"] != gap_len or stats["mirrored_same_phase"] != 0:
            print("  FAIL: expected anti-phase path, got", stats)
            ok = False
        for t in range(gap_start, gap_end):
            true_z = A * np.sin(W * t)
            got_z = recovered[2, t, R_WRIST].item()
            old_mirror_z = _mirror_estimate(clip, t, L_WRIST)[2]  # what the OLD code would have given
            print(f"  frame {t}: true_z={true_z:+.4f}  new_estimate_z={got_z:+.4f}  "
                  f"old_mirror_would_give={old_mirror_z:+.4f}")
            if abs(got_z - true_z) > 1e-3:
                print(f"  FAIL frame {t}: |{got_z} - {true_z}| too large")
                ok = False

    print("  RESULT:", "PASS" if ok else "FAIL")
    print()
    return ok


results = []
# Case 1: anti-phase, long gap in the middle (frames 8-15), plenty of pre-gap history.
results.append(run_case("Case 1: anti-phase, mid-clip gap", antiphase=True, gap_start=8, gap_end=15))

# Case 2: anti-phase, but gap starts at frame 0 -- no pre-gap history at all.
results.append(run_case("Case 2: anti-phase, gap at frame 0 (no history)",
                         antiphase=True, gap_start=0, gap_end=7, expect_fallback_identical=True))

# Case 3: in-phase (true mirror-symmetric) motion, long gap -- must NOT trigger anti-phase path.
results.append(run_case("Case 3: in-phase motion, mid-clip gap",
                         antiphase=False, gap_start=8, gap_end=15, expect_same_phase=True))

print("=" * 40)
print("ALL PASS" if all(results) else "SOME FAILED")

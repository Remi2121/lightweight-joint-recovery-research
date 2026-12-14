"""
Targeted check of the anti-phase mirror fix on real held-out clips from
action classes expected to have asymmetric (anti-phase) arm/leg motion:
kicking, staggering, punching, hopping, walking towards/apart.

Reports, per clip: how many runs the anti-phase branch actually fired on,
and compares the new estimate's error against what the OLD plain mirror
estimate would have given on the exact same hidden joint-frames -- so the
effect of the fix is isolated, not mixed in with other noise.

Usage:
    PYTHONPATH=. python test_antiphase_actions.py
"""

import numpy as np
import torch

from src.datasets.ntu60 import NTU60Dataset
from src.occlusion import occlude_bursty
from src.recovery_selective import recover_selective, _mirror_estimate
from src.action_labels import NTU60_ACTIONS

TARGET_ACTIONS = {
    23: "kicking something", 41: "staggering", 49: "punching/slapping",
    25: "hopping", 50: "kicking other person",
    58: "walking towards each other", 59: "walking apart from each other",
}

rng = np.random.default_rng(42)
dataset = NTU60Dataset("data/ntu60/test.pkl", split="xsub_val", clip_len=30, augment=False)

by_label = {lbl: [] for lbl in TARGET_ACTIONS}
for i in range(len(dataset)):
    _, label = dataset[i]
    if label in by_label:
        by_label[label].append(i)

print("Held-out clips available per target action:")
for lbl, idxs in by_label.items():
    print(f"  {NTU60_ACTIONS[lbl]:<30} {len(idxs)} clips")
print()

total_antiphase_runs = 0
new_errors, old_errors = [], []

for lbl, idxs in by_label.items():
    for idx in idxs[:15]:  # cap per action to keep this quick
        truth_clip, _ = dataset[idx]
        occluded, mask = occlude_bursty(truth_clip.numpy(), rng=rng)
        occluded_t = torch.from_numpy(occluded).float()
        recovered, stats = recover_selective(occluded_t, mask)

        if stats["mirrored_anti_phase"] == 0:
            continue
        total_antiphase_runs += stats["mirrored_anti_phase"]

        # For every hidden joint-frame, compare new estimate vs what the
        # OLD plain mirror would have given, against the real truth.
        T, V = mask.shape
        from src.skeleton_layout import LEFT_RIGHT_PAIRS_MAP, CENTER_JOINTS
        for v in range(V):
            if v in CENTER_JOINTS or v not in LEFT_RIGHT_PAIRS_MAP:
                continue
            mirror_v = LEFT_RIGHT_PAIRS_MAP[v]
            for t in range(T):
                if not mask[t, v]:
                    continue
                real = truth_clip[:, t, v].numpy()
                new_guess = recovered[:, t, v].numpy()
                old_guess = _mirror_estimate(occluded, t, mirror_v)
                new_errors.append(float(np.linalg.norm(new_guess - real)))
                old_errors.append(float(np.linalg.norm(old_guess - real)))

print(f"Total anti-phase runs triggered across these actions: {total_antiphase_runs}")
if new_errors:
    print(f"Joint-frames compared (old-mirror-would-give vs new-fix): {len(new_errors)}")
    print(f"  Old plain-mirror average error: {np.mean(old_errors):.4f}")
    print(f"  New fix average error:          {np.mean(new_errors):.4f}")
else:
    print("No anti-phase runs triggered in this sample -- nothing to compare.")

import numpy as np
import torch

from src.datasets.ntu60 import NTU60Dataset
from src.occlusion import occlude_bursty
from src.recovery_selective import recover_selective

NUM_CLIPS = 50
rng = np.random.default_rng(42)

dataset = NTU60Dataset("data/ntu60/test.pkl", split="xsub_val", clip_len=30, augment=False)
print(f"Loaded {len(dataset)} held-out clips (never used in training)")

indices = rng.choice(len(dataset), size=NUM_CLIPS, replace=False)

all_errors = []
for idx in indices:
    truth_clip, _ = dataset[int(idx)]  # (C, T, V), real ground-truth positions
    occluded, mask = occlude_bursty(truth_clip.numpy(), rng=rng)
    occluded_t = torch.from_numpy(occluded).float()
    recovered, stats = recover_selective(occluded_t, mask)

    # Only compare the joint-frames that were actually hidden -- for those,
    # recovered holds a guess, truth_clip holds the real answer.
    T, V = mask.shape
    for t in range(T):
        for v in range(V):
            if mask[t, v]:
                guess = recovered[:, t, v].numpy()
                real = truth_clip[:, t, v].numpy()
                dist = float(np.linalg.norm(guess - real))
                all_errors.append(dist)

all_errors = np.array(all_errors)
print(f"\nTested on {NUM_CLIPS} held-out clips, {len(all_errors)} hidden joint-frames total")
print(f"Average position error: {all_errors.mean():.4f} (torso-length units)")
print(f"Median position error:  {np.median(all_errors):.4f}")
print(f"Worst-case error:       {all_errors.max():.4f}")
print(f"Best-case error:        {all_errors.min():.4f}")

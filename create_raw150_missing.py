"""
Takes data/ntu60/test_raw150.pkl (150 real clips parsed from the raw NTU
skeleton zip) and creates a second file with some joints randomly hidden
on purpose -- same occlusion method used everywhere else in this project
(occlude_bursty), so it's consistent with all other results.

test_raw150.pkl itself stays as the "ground truth" file. This script only
creates the "missing" counterpart. Upload both into the dashboard's
PKL Test tab (truth = test_raw150.pkl, missing = test_raw150_missing.pkl)
to check the model against this raw-extracted data.

Usage:
    python create_raw150_missing.py
"""

import pickle

import numpy as np

from src.occlusion import occlude_bursty

IN_PATH = r"data\ntu60\test_raw150.pkl"
OUT_PATH = r"data\ntu60\test_raw150_missing.pkl"

rng = np.random.default_rng(42)

with open(IN_PATH, "rb") as f:
    data = pickle.load(f)

missing_annotations = []
for i, ann in enumerate(data["annotations"]):
    keypoint = ann["keypoint"][0]            # (T, 25, 3)
    clip = keypoint.transpose(2, 0, 1)        # (C, T, V)
    occluded, mask = occlude_bursty(clip, rng=rng)
    occ_ktv = occluded.transpose(1, 2, 0)[None, ...]  # (1, T, V, C)

    missing_annotations.append({
        "frame_dir": ann["frame_dir"],
        "label": ann["label"],
        "keypoint": occ_ktv.astype(np.float32),
        "missing_mask": mask,
        "total_frames": occ_ktv.shape[1],
    })
    print(f"  [{i + 1}/{len(data['annotations'])}] {ann['frame_dir']} -- {mask.sum()} joint-frames hidden")

out_data = {
    "split": {"xsub_val": [a["frame_dir"] for a in missing_annotations]},
    "annotations": missing_annotations,
}
with open(OUT_PATH, "wb") as f:
    pickle.dump(out_data, f)

print(f"\nSaved {len(missing_annotations)} clips to {OUT_PATH}")

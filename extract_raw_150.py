"""
Pulls 150 raw .skeleton files out of nturgbd_skeletons_s001_to_s017.zip,
parses them (official NTU RGB+D raw text format), and saves them into a
pkl file with the same structure as test.pkl -- so it can be used the
same way (e.g. with NTU60Dataset(pkl_path=..., split="xsub_val")).

Usage:
    python extract_raw_150.py
"""

import pickle
import re
import zipfile

import numpy as np

ZIP_PATH = r"data\ntu60\nturgbd_skeletons_s001_to_s017.zip"
OUT_PATH = r"data\ntu60\test_raw150.pkl"
NUM_FILES = 150


def parse_skeleton_file(text):
    """Official NTU RGB+D raw .skeleton format. Returns (T, 25, 3) for body 0 only."""
    lines = text.splitlines()
    idx = 0
    num_frames = int(lines[idx]); idx += 1
    frames = []
    for _ in range(num_frames):
        num_bodies = int(lines[idx]); idx += 1
        frame_joints = None
        for b in range(num_bodies):
            idx += 1  # body info line (bodyID, clipedEdges, ... trackingState)
            num_joints = int(lines[idx]); idx += 1
            joints = np.zeros((25, 3), dtype=np.float32)
            for j in range(num_joints):
                parts = lines[idx].split()
                idx += 1
                if j < 25:
                    joints[j] = [float(parts[0]), float(parts[1]), float(parts[2])]
            if b == 0:
                frame_joints = joints  # only keep the primary actor, body 0
        frames.append(frame_joints if frame_joints is not None else np.zeros((25, 3), dtype=np.float32))
    return np.stack(frames)  # (T, 25, 3)


def main():
    z = zipfile.ZipFile(ZIP_PATH)
    names = [n for n in z.namelist() if n.endswith(".skeleton")][:NUM_FILES]
    print(f"Found {len(names)} .skeleton files to process")

    annotations = []
    for i, name in enumerate(names):
        text = z.read(name).decode("utf-8")
        base = name.split("/")[-1]
        m = re.search(r"A(\d+)", base)
        action_idx = int(m.group(1)) - 1  # 0-indexed, matches existing convention

        keypoint = parse_skeleton_file(text)  # (T, 25, 3)
        frame_dir = base.replace(".skeleton", "")
        annotations.append({
            "frame_dir": frame_dir,
            "label": action_idx,
            "keypoint": keypoint[None, ...].astype(np.float32),  # (1, T, 25, 3)
            "total_frames": keypoint.shape[0],
        })
        print(f"  [{i + 1}/{len(names)}] {frame_dir}")

    data = {
        "split": {"xsub_val": [a["frame_dir"] for a in annotations]},
        "annotations": annotations,
    }
    with open(OUT_PATH, "wb") as f:
        pickle.dump(data, f)

    print(f"Saved {len(annotations)} clips to {OUT_PATH}")


if __name__ == "__main__":
    main()

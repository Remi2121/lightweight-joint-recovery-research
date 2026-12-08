"""
Generates a small set of fake PKU-MMD-format files, matching the exact
layout src/datasets/pku_mmd.py expects, so the data -> model -> prediction
pipeline (src/train.py) can be smoke-tested end to end before the real
PKU-MMD download is available.

This is throwaway test data only -- random walks standing in for real
skeleton motion, random label boundaries standing in for real actions.
It proves the CODE works; it says nothing about model accuracy.

Usage:
    python scripts/make_fake_pku_mmd.py
"""

import os

import numpy as np

NUM_JOINTS = 25
NUM_CHANNELS = 3
MAX_BODIES_RAW = 2
NUM_CLASSES = 5
NUM_SEQUENCES = 3
FRAMES_PER_SEQUENCE = 150
INSTANCES_PER_SEQUENCE = 4

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "pku_mmd", "raw")


def make_sequence(rng, num_frames):
    """Random-walk skeleton for 2 bodies -- same layout _parse_skeleton_file expects."""
    steps = rng.normal(scale=0.02, size=(num_frames, MAX_BODIES_RAW, NUM_JOINTS, NUM_CHANNELS))
    walk = np.cumsum(steps, axis=0)
    # keep body 2 "absent" most of the time (PKU-MMD clips are often single-person)
    walk[:, 1, :, :] = 0.0
    return walk.astype(np.float32)


def make_labels(rng, num_frames, num_instances, num_classes):
    instances = []
    cursor = 0
    remaining = num_frames
    for i in range(num_instances):
        if remaining < 10:
            break
        gap = rng.integers(0, 10)
        cursor += gap
        remaining -= gap
        length = rng.integers(10, max(11, min(40, remaining)))
        start = cursor
        end = min(num_frames - 1, start + length)
        label_id = rng.integers(0, num_classes)
        conf = round(float(rng.uniform(0.7, 1.0)), 2)
        instances.append((label_id, start, end, conf))
        cursor = end
        remaining = num_frames - cursor
    return instances


def write_skeleton_file(path, frames):
    with open(path, "w") as f:
        for frame in frames:
            flat = frame.reshape(-1)
            f.write(" ".join(f"{v:.4f}" for v in flat) + "\n")


def write_label_file(path, instances):
    with open(path, "w") as f:
        for label_id, start, end, conf in instances:
            f.write(f"{label_id},{start},{end},{conf}\n")


def main():
    rng = np.random.default_rng(42)
    skeleton_dir = os.path.join(OUT_DIR, "Skeleton")
    label_dir = os.path.join(OUT_DIR, "Label")
    os.makedirs(skeleton_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    for seq_i in range(NUM_SEQUENCES):
        seq_name = f"{seq_i:04d}-L"
        frames = make_sequence(rng, FRAMES_PER_SEQUENCE)
        instances = make_labels(rng, FRAMES_PER_SEQUENCE, INSTANCES_PER_SEQUENCE, NUM_CLASSES)

        write_skeleton_file(os.path.join(skeleton_dir, f"{seq_name}.skeleton"), frames)
        write_label_file(os.path.join(label_dir, f"{seq_name}.txt"), instances)
        print(f"Wrote {seq_name}: {FRAMES_PER_SEQUENCE} frames, {len(instances)} action instances")

    print(f"\nFake PKU-MMD-format data written to: {os.path.abspath(OUT_DIR)}")
    print("This is throwaway test data (random motion) -- replace with the real")
    print("download before measuring any real accuracy numbers.")


if __name__ == "__main__":
    main()

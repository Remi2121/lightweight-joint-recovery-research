"""
NTU RGB+D 60 skeleton dataset loader (PYSKL-format .pkl).

Expected file: data/ntu60/ntu60_3danno.pkl (or the Google Drive mount path
when running in Colab, e.g. /content/drive/MyDrive/FYP_data/ntu60/ntu60_3danno.pkl)

The .pkl already has skeletons baked in (no raw-file parsing needed, unlike
PKU-MMD). Its structure:
    {
        "split": {"xsub_train": [frame_dir, ...], "xsub_val": [...], ...},
        "annotations": [
            {"frame_dir": "S001C001P001R001A001", "label": 0,
             "keypoint": ndarray (M, T, V, C), "total_frames": T},
            ...
        ]
    }
M = number of tracked bodies in the clip (this project only uses body 0 --
single-person scope), T = frame count (varies per clip), V = 25 joints,
C = 3 (x, y, z). label is already 0-indexed (0..59).
"""

import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

NUM_JOINTS = 25
NUM_CHANNELS = 3
NUM_CLASSES = 60


class NTU60Dataset(Dataset):
    """
    Single-person, fixed-length clips from the NTU60 PYSKL .pkl.

    Each sample: (skeleton, label)
        skeleton: FloatTensor (NUM_CHANNELS, clip_len, NUM_JOINTS)  -- ST-GCN input layout
        label:    int class id (0..59)
    """

    def __init__(self, pkl_path, split="xsub_train", clip_len=30, body_idx=0, augment=False):
        self.clip_len = clip_len
        self.body_idx = body_idx
        self.augment = augment

        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        wanted_names = set(data["split"][split])
        by_name = {ann["frame_dir"]: ann for ann in data["annotations"]}

        self.samples = []  # list of (keypoint ndarray, label)
        for name in wanted_names:
            ann = by_name.get(name)
            if ann is None:
                continue  # listed in split but missing an annotation (shouldn't normally happen)
            self.samples.append((ann["keypoint"], ann["label"]))

    def __len__(self):
        return len(self.samples)

    def _normalize(self, segment):
        """segment: (T, V, C). Centers each frame at SpineBase (joint 0) and
        scales by that frame's torso length (SpineBase to SpineShoulder,
        joint 20). This must match src/pose_extraction.py's _normalize()
        exactly -- that function is what turns a live dashboard video into
        this same representation. Before this fix, training fed raw
        absolute Kinect-camera coordinates (e.g. Z around 3-4, meters from
        the camera) while the dashboard fed centered/torso-scaled values
        (order of 1) -- two completely different numeric representations,
        regardless of how correct the camera angle/orientation was."""
        out = segment.copy()
        for t in range(segment.shape[0]):
            center = segment[t, 0].copy()
            torso = float(np.linalg.norm(segment[t, 20] - segment[t, 0]))
            if torso < 1e-6:
                torso = 1.0
            out[t] = (segment[t] - center) / torso
        return out

    def _augment(self, segment):
        """segment: (T, V, C). Randomly rotates, scales and shifts the whole
        clip -- simulates the live dashboard's real-world cameras (different
        angle/distance/framing from NTU60's fixed lab Kinect setup), so the
        model doesn't overfit to one exact camera geometry. Applied once per
        clip (same transform across all frames), not per frame, since a real
        camera's position doesn't change mid-clip."""
        # Rotation around the vertical (Y) axis -- a different horizontal
        # viewing angle, the most common real-world camera difference.
        theta = np.random.uniform(-np.pi / 6, np.pi / 6)  # +/- 30 degrees
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rot_y = np.array([
            [cos_t, 0, sin_t],
            [0, 1, 0],
            [-sin_t, 0, cos_t],
        ], dtype=np.float32)
        segment = segment @ rot_y.T

        # Scale -- a closer/further camera.
        scale = np.random.uniform(0.85, 1.15)
        segment = segment * scale

        # Small translation -- imperfect framing/centering.
        shift = np.random.uniform(-0.05, 0.05, size=(1, 1, NUM_CHANNELS)).astype(np.float32)
        segment = segment + shift

        return segment.astype(np.float32)

    def _load_clip(self, keypoint):
        # keypoint: (M, T, V, C) -> take the primary actor only
        segment = np.asarray(keypoint[self.body_idx], dtype=np.float32)  # (T, V, C)
        T_seg = segment.shape[0]

        if T_seg == 0:
            segment = np.zeros((self.clip_len, NUM_JOINTS, NUM_CHANNELS), dtype=np.float32)
        elif T_seg < self.clip_len:
            pad = np.tile(segment[-1:], (self.clip_len - T_seg, 1, 1))
            segment = np.concatenate([segment, pad], axis=0)
        else:
            idx = np.linspace(0, T_seg - 1, self.clip_len).astype(int)
            segment = segment[idx]

        segment = self._normalize(segment)

        if self.augment:
            segment = self._augment(segment)

        # (T, J, C) -> (C, T, J) to match ST-GCN's expected input layout
        return segment.transpose(2, 0, 1)

    def __getitem__(self, i):
        keypoint, label = self.samples[i]
        clip = self._load_clip(keypoint)
        return torch.from_numpy(clip).float(), label

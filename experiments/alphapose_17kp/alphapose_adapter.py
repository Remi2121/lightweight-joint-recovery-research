"""
AlphaPose's results.json (COCO 17-keypoint, 2D) -> the same 25-joint
NTU-style (joints_seq, mask_seq) format that src.pose_extraction produces
from MediaPipe, so the trained ST-GCN model and recover_selective() can be
driven by either pose backend interchangeably.

AlphaPose's Fast-Pose ResNet50 model only outputs 2D image coordinates
(x, y) plus a confidence score per keypoint -- no depth. The project's
model was trained on NTU60's real Kinect-depth 3D skeletons, so this
adapter always sets z=0 for every joint it derives from AlphaPose. This
is an honest limitation of the comparison, not a bug: it means AlphaPose
input is missing a channel of information MediaPipe's rough z-estimate
at least attempts to approximate.

Only 13 of the 25 NTU joints have a direct COCO equivalent. 3 more
(Neck, SpineBase, SpineShoulder, SpineMid) are derivable as midpoints,
same as src.pose_extraction does for MediaPipe. The remaining 8 joints
(both hands, both hand-tips, both thumbs, both feet) have no COCO
keypoint at all -- they are always marked "missing" here and left for
recover_selective() to fill in, the same mechanism already used for
real occlusion.
"""

import json
import os
from collections import defaultdict

import numpy as np

from src.datasets.ntu60 import NUM_JOINTS, NUM_CHANNELS  # 25, 3
from src.pose_extraction import _normalize, resample_window  # reuse, don't duplicate

CONF_THRESHOLD = 0.3  # AlphaPose per-keypoint confidence; below this, treat as missing

# COCO-17 keypoint indices, AlphaPose's / standard COCO ordering.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

# COCO keypoint used for each NTU joint (project's joint numbering, see
# src.pose_extraction._DIRECT_MAP / NTU_BONES for the same scheme).
# Joints not listed here have no COCO equivalent -- always missing.
_DIRECT_MAP = {
    3: NOSE,            # Head
    4: L_SHOULDER,
    5: L_ELBOW,
    6: L_WRIST,
    8: R_SHOULDER,
    9: R_ELBOW,
    10: R_WRIST,
    12: L_HIP,
    13: L_KNEE,
    14: L_ANKLE,
    16: R_HIP,
    17: R_KNEE,
    18: R_ANKLE,
}

# NTU joints AlphaPose's COCO-17 output structurally cannot provide.
_ALWAYS_MISSING = [7, 11, 15, 19, 21, 22, 23, 24]  # LHand, RHand, LFoot, RFoot, LHandTip, LThumb, RHandTip, RThumb


def _frame_index_from_image_id(image_id):
    """AlphaPose names frames like '000001.jpg' or '0.jpg' -- extract the
    leading integer regardless of padding/extension."""
    stem = os.path.splitext(image_id)[0]
    return int(stem)


def load_alphapose_json(json_path):
    """Groups AlphaPose's flat detection list by frame, keeping only the
    highest-confidence person per frame (this project's pipeline assumes
    a single actor, same as the MediaPipe path).

    Returns: dict {frame_index: (keypoints (17,2) float32, conf (17,) float32)}
    """
    with open(json_path) as f:
        detections = json.load(f)

    best_per_frame = {}
    for det in detections:
        frame_idx = _frame_index_from_image_id(det["image_id"])
        score = det.get("score", 0.0)
        if frame_idx in best_per_frame and best_per_frame[frame_idx][0] >= score:
            continue
        kp_flat = det["keypoints"]  # [x0,y0,c0, x1,y1,c1, ...] len 51
        kp = np.array(kp_flat, dtype=np.float32).reshape(17, 3)
        best_per_frame[frame_idx] = (score, kp[:, :2], kp[:, 2])

    return {idx: (xy, conf) for idx, (_, xy, conf) in best_per_frame.items()}


def _frame_to_ntu25(keypoints, conf):
    """One frame: COCO-17 (17,2) xy + (17,) conf -> NTU-25 (25,3) joints
    [z always 0] + (25,) bool missing mask."""
    joints = np.zeros((NUM_JOINTS, NUM_CHANNELS), dtype=np.float32)
    missing = np.zeros(NUM_JOINTS, dtype=bool)
    missing[_ALWAYS_MISSING] = True

    for ntu_idx, coco_idx in _DIRECT_MAP.items():
        if conf[coco_idx] < CONF_THRESHOLD:
            missing[ntu_idx] = True
        else:
            joints[ntu_idx, 0] = keypoints[coco_idx, 0]
            joints[ntu_idx, 1] = keypoints[coco_idx, 1]
            # joints[ntu_idx, 2] stays 0 -- no depth from a 2D pose model

    l_sh_ok = conf[L_SHOULDER] >= CONF_THRESHOLD
    r_sh_ok = conf[R_SHOULDER] >= CONF_THRESHOLD
    l_hip_ok = conf[L_HIP] >= CONF_THRESHOLD
    r_hip_ok = conf[R_HIP] >= CONF_THRESHOLD
    shoulders_ok = l_sh_ok and r_sh_ok
    hips_ok = l_hip_ok and r_hip_ok

    if shoulders_ok:
        sm = (keypoints[L_SHOULDER] + keypoints[R_SHOULDER]) / 2.0
        joints[2, :2] = sm   # Neck
        joints[20, :2] = sm  # SpineShoulder
    else:
        missing[2] = missing[20] = True

    if hips_ok:
        hm = (keypoints[L_HIP] + keypoints[R_HIP]) / 2.0
        joints[0, :2] = hm  # SpineBase
    else:
        missing[0] = True

    if shoulders_ok and hips_ok:
        joints[1, :2] = (joints[20, :2] + joints[0, :2]) / 2.0  # SpineMid
    else:
        missing[1] = True

    return joints, missing


def alphapose_json_to_sequence(json_path):
    """Full AlphaPose results.json -> (joints_seq, mask_seq), same shapes
    and normalization convention as src.pose_extraction.extract_raw_sequence,
    so the rest of the pipeline (resample_window, recover_selective, the
    trained model) doesn't need to know which pose backend produced it.
    """
    frames = load_alphapose_json(json_path)
    if not frames:
        raise ValueError(f"No detections found in {json_path}")

    num_frames = max(frames.keys()) + 1
    frames_joints, frames_mask = [], []
    for t in range(num_frames):
        if t not in frames:
            frames_joints.append(np.zeros((NUM_JOINTS, NUM_CHANNELS), dtype=np.float32))
            frames_mask.append(np.ones(NUM_JOINTS, dtype=bool))
            continue
        xy, conf = frames[t]
        joints, missing = _frame_to_ntu25(xy, conf)
        frames_joints.append(joints)
        frames_mask.append(missing)

    joints_seq = np.stack(frames_joints)  # (T, V, C)
    mask_seq = np.stack(frames_mask)      # (T, V)
    joints_seq = _normalize(joints_seq, mask_seq)
    return joints_seq, mask_seq


def alphapose_json_to_windows(json_path, clip_len=30, window_seconds=3.0, num_windows=5, fps=25.0):
    """Same multi-window cutting as src.pose_extraction.extract_skeleton_windows,
    just driven by an AlphaPose JSON file instead of running MediaPipe live."""
    joints_seq, mask_seq = alphapose_json_to_sequence(json_path)
    T = joints_seq.shape[0]
    window_frames = max(int(window_seconds * fps), clip_len)

    if T <= window_frames:
        starts = [0]
        window_frames = T
    else:
        starts = np.linspace(0, T - window_frames, num_windows).astype(int)

    windows = []
    for s in starts:
        clip, mask = resample_window(joints_seq, mask_seq, s, s + window_frames, clip_len)
        windows.append((clip, mask))
    return windows

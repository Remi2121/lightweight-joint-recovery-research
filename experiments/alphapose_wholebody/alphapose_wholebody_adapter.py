"""
AlphaPose's wholebody 136-keypoint results.json (Halpe-136 / COCO-WholeBody
format: body+face+both hands+both feet, still 2D only) -> the same 25-joint
NTU-style (joints_seq, mask_seq) format produced by src.pose_extraction
(MediaPipe) and experiments/alphapose_17kp/alphapose_adapter.py (COCO-17).

Unlike the COCO-17 model, this model actually detects hands and feet, so the
8 NTU joints the 17-point adapter always had to mark "missing" for an entire
clip (both hands, both hand-tips, both thumbs, both feet) can now get real
2D positions -- still z=0 (no depth, same honest limitation as before), but
no longer frozen at (0,0,0) for the whole clip with no way to recover them.

Keypoint layout confirmed directly from this checkpoint's own dataset class
(alphapose/datasets/halpe_coco_wholebody_136.py, joint_pairs list), not
guessed:
  0-16:   same order as COCO-17 (nose, eyes, ears, shoulders, elbows,
          wrists, hips, knees, ankles)
  17-19:  Head, Neck, Hip-center
  20-25:  LBigToe, RBigToe, LSmallToe, RSmallToe, LHeel, RHeel
  26-93:  face (68 points, unused here)
  94-114: left hand, 21 points (0=wrist, 1-4=thumb, 5-8=index, 9-12=middle,
          13-16=ring, 17-20=pinky)
  115-135: right hand, same 21-point layout, offset +21
"""

import json
import os

import numpy as np

from src.datasets.ntu60 import NUM_JOINTS, NUM_CHANNELS  # 25, 3
from src.pose_extraction import _normalize, resample_window  # reuse, don't duplicate

CONF_THRESHOLD = 0.3

NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

L_BIGTOE, R_BIGTOE = 20, 21
L_SMALLTOE, R_SMALLTOE = 22, 23

L_HAND_WRIST = 94
L_THUMB_TIP = 98
L_MIDDLE_TIP = 106
R_HAND_WRIST = 115
R_THUMB_TIP = 119
R_MIDDLE_TIP = 127

# Direct-equivalent NTU joints. Same 13 as the 17-point adapter, plus the
# 6 of the 8 previously-always-missing joints that map to a single source
# keypoint (hands, hand-tips, thumbs). Feet need averaging two toe points,
# so they're handled separately in _FOOT_MAP below.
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
    7: L_HAND_WRIST,     # LHand
    11: R_HAND_WRIST,    # RHand
    21: L_MIDDLE_TIP,    # LHandTip
    22: L_THUMB_TIP,     # LThumb
    23: R_MIDDLE_TIP,    # RHandTip
    24: R_THUMB_TIP,     # RThumb
}

# NTU foot joints -- averaged from big toe + small toe (falls back to
# whichever one is confident if only one of the two is).
_FOOT_MAP = {
    15: (L_BIGTOE, L_SMALLTOE),   # LFoot
    19: (R_BIGTOE, R_SMALLTOE),   # RFoot
}


def _frame_index_from_image_id(image_id):
    """AlphaPose names frames like '000001.jpg' or '0.jpg' -- extract the
    leading integer regardless of padding/extension."""
    stem = os.path.splitext(image_id)[0]
    return int(stem)


def load_alphapose_json(json_path):
    """Groups AlphaPose's flat detection list by frame, keeping only the
    highest-confidence person per frame (single-actor pipeline, same as
    the 17-point adapter and the MediaPipe path).

    Returns: dict {frame_index: (keypoints (136,2) float32, conf (136,) float32)}
    """
    with open(json_path) as f:
        detections = json.load(f)

    best_per_frame = {}
    for det in detections:
        frame_idx = _frame_index_from_image_id(det["image_id"])
        score = det.get("score", 0.0)
        if frame_idx in best_per_frame and best_per_frame[frame_idx][0] >= score:
            continue
        kp_flat = det["keypoints"]  # [x0,y0,c0, ...] len 408 (136*3)
        kp = np.array(kp_flat, dtype=np.float32).reshape(136, 3)
        best_per_frame[frame_idx] = (score, kp[:, :2], kp[:, 2])

    return {idx: (xy, conf) for idx, (_, xy, conf) in best_per_frame.items()}


def _frame_to_ntu25(keypoints, conf):
    """One frame: wholebody-136 (136,2) xy + (136,) conf -> NTU-25 (25,3)
    joints [z always 0] + (25,) bool missing mask."""
    joints = np.zeros((NUM_JOINTS, NUM_CHANNELS), dtype=np.float32)
    missing = np.zeros(NUM_JOINTS, dtype=bool)

    for ntu_idx, src_idx in _DIRECT_MAP.items():
        if conf[src_idx] < CONF_THRESHOLD:
            missing[ntu_idx] = True
        else:
            joints[ntu_idx, 0] = keypoints[src_idx, 0]
            joints[ntu_idx, 1] = keypoints[src_idx, 1]

    for ntu_idx, (toe_a, toe_b) in _FOOT_MAP.items():
        a_ok = conf[toe_a] >= CONF_THRESHOLD
        b_ok = conf[toe_b] >= CONF_THRESHOLD
        if a_ok and b_ok:
            joints[ntu_idx, :2] = (keypoints[toe_a] + keypoints[toe_b]) / 2.0
        elif a_ok:
            joints[ntu_idx, :2] = keypoints[toe_a]
        elif b_ok:
            joints[ntu_idx, :2] = keypoints[toe_b]
        else:
            missing[ntu_idx] = True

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


def alphapose_wholebody_json_to_sequence(json_path):
    """Full AlphaPose wholebody results.json -> (joints_seq, mask_seq), same
    shapes and normalization convention as src.pose_extraction.extract_raw_sequence
    and the 17-point adapter, so the rest of the pipeline doesn't need to know
    which pose backend/keypoint set produced it."""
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


def alphapose_wholebody_json_to_windows(json_path, clip_len=30, window_seconds=3.0, num_windows=5, fps=25.0):
    """Same multi-window cutting as src.pose_extraction.extract_skeleton_windows
    and the 17-point adapter, just driven by a wholebody AlphaPose JSON file."""
    joints_seq, mask_seq = alphapose_wholebody_json_to_sequence(json_path)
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

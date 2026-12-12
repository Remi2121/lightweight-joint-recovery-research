"""
Video -> 25-joint NTU-style skeleton sequence, using MediaPipe's
PoseLandmarker (Tasks API, 33 body landmarks). This is what turns an
uploaded video in the live dashboard into the same (C, T, V) input
shape the trained model expects, plus a (T, V) missing-joint mask for
recover_selective().

A joint is marked "missing" for a frame when MediaPipe's own detection
confidence (its per-landmark "visibility" score) is too low -- this is
real occlusion/detection failure, not synthetic test occlusion.

Note: this uses the Tasks API (PoseLandmarker), not the older
mp.solutions.pose -- the legacy Solutions API's compiled bindings are
incompatible with the protobuf version installed in this environment
(crashes on creation). The Tasks API needs a one-time model download
to models/pose_landmarker_lite.task (see MODEL_PATH below).
"""

import os

import cv2
import imageio
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.datasets.ntu60 import NUM_JOINTS, NUM_CHANNELS  # 25, 3

VISIBILITY_THRESHOLD = 0.5

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(_REPO_ROOT, "models", "pose_landmarker_lite.task")

# Standard 33-point BlazePose landmark indices (MediaPipe's own topology,
# same numbering in both the old Solutions API and the Tasks API).
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_PINKY, RIGHT_PINKY = 17, 18
LEFT_INDEX, RIGHT_INDEX = 19, 20
LEFT_THUMB, RIGHT_THUMB = 21, 22
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX = 31, 32

# MediaPipe landmark used for each NTU joint that has a direct one-to-one
# match. The 4 joints not listed here (SpineBase, SpineMid, Neck,
# SpineShoulder) don't exist as single MediaPipe points -- they're
# computed from shoulder/hip midpoints in _extract_frame_joints below.
_DIRECT_MAP = {
    3: NOSE,                 # Head
    4: LEFT_SHOULDER,
    5: LEFT_ELBOW,
    6: LEFT_WRIST,
    7: LEFT_PINKY,            # LHand (palm-side proxy)
    8: RIGHT_SHOULDER,
    9: RIGHT_ELBOW,
    10: RIGHT_WRIST,
    11: RIGHT_PINKY,
    12: LEFT_HIP,
    13: LEFT_KNEE,
    14: LEFT_ANKLE,
    15: LEFT_FOOT_INDEX,
    16: RIGHT_HIP,
    17: RIGHT_KNEE,
    18: RIGHT_ANKLE,
    19: RIGHT_FOOT_INDEX,
    21: LEFT_INDEX,           # LHandTip
    22: LEFT_THUMB,
    23: RIGHT_INDEX,
    24: RIGHT_THUMB,
}

_landmarker = None


def _get_landmarker():
    """Lazily create one PoseLandmarker and reuse it across calls (loading
    the model is the expensive part)."""
    global _landmarker
    if _landmarker is None:
        # IMAGE mode (stateless, one call per frame) rather than VIDEO mode:
        # VIDEO mode requires a single landmarker instance to see strictly
        # increasing timestamps for its whole lifetime, which breaks the
        # moment this shared instance is reused for a second uploaded video
        # (its own timestamps would restart from 0). IMAGE mode has no such
        # cross-call state, so one landmarker can safely serve every request.
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
        )
        _landmarker = vision.PoseLandmarker.create_from_options(options)
    return _landmarker


def _pt(landmarks, idx):
    lm = landmarks[idx]
    vis = lm.visibility if lm.visibility is not None else 0.0
    # MediaPipe's normalized image coords increase Y downward (y=0 top of
    # frame); NTU60's training data increases Y upward (head > hip > ankle).
    # Flip Y here so the model sees the same "up is positive" convention it
    # was trained on -- without this, every live-dashboard skeleton is fed
    # in upside-down relative to training data.
    return np.array([lm.x, -lm.y, lm.z], dtype=np.float32), vis


def _extract_frame_joints(landmarks):
    """landmarks: one detected pose's list of 33 NormalizedLandmark.
    Returns (joints (25,3) float32, missing (25,) bool)."""
    joints = np.zeros((NUM_JOINTS, NUM_CHANNELS), dtype=np.float32)
    missing = np.zeros(NUM_JOINTS, dtype=bool)

    for ntu_idx, mp_idx in _DIRECT_MAP.items():
        xyz, vis = _pt(landmarks, mp_idx)
        if vis < VISIBILITY_THRESHOLD:
            missing[ntu_idx] = True
        else:
            joints[ntu_idx] = xyz

    l_sh, v_lsh = _pt(landmarks, LEFT_SHOULDER)
    r_sh, v_rsh = _pt(landmarks, RIGHT_SHOULDER)
    l_hip, v_lhip = _pt(landmarks, LEFT_HIP)
    r_hip, v_rhip = _pt(landmarks, RIGHT_HIP)

    shoulders_ok = v_lsh >= VISIBILITY_THRESHOLD and v_rsh >= VISIBILITY_THRESHOLD
    hips_ok = v_lhip >= VISIBILITY_THRESHOLD and v_rhip >= VISIBILITY_THRESHOLD

    if shoulders_ok:
        shoulder_mid = (l_sh + r_sh) / 2.0
        joints[2] = shoulder_mid   # Neck
        joints[20] = shoulder_mid  # SpineShoulder
    else:
        missing[2] = missing[20] = True

    if hips_ok:
        hip_mid = (l_hip + r_hip) / 2.0
        joints[0] = hip_mid  # SpineBase
    else:
        missing[0] = True

    if shoulders_ok and hips_ok:
        joints[1] = (shoulder_mid + hip_mid) / 2.0  # SpineMid
    else:
        missing[1] = True

    return joints, missing


def _normalize(joints_seq, mask_seq):
    """
    MediaPipe gives camera-relative, image-normalized coordinates;
    the model was trained on real-world skeleton coordinates centered
    differently. Per frame: shift so SpineBase (the hip center) is the
    origin, and scale by that frame's torso length (SpineBase to
    SpineShoulder), so the numbers sit on a comparable scale to what
    the model saw during training -- not an exact match, since this is
    a different camera/sensor setup than NTU60's, but it keeps the
    live demo roughly in-distribution rather than wildly off-scale.
    """
    out = joints_seq.copy()
    for t in range(joints_seq.shape[0]):
        if mask_seq[t, 0]:
            continue  # no SpineBase this frame -- leave as zeros, recovery fixes it later
        center = joints_seq[t, 0].copy()
        torso = 1.0
        if not mask_seq[t, 20]:
            torso = float(np.linalg.norm(joints_seq[t, 20] - joints_seq[t, 0]))
            if torso < 1e-6:
                torso = 1.0
        valid = ~mask_seq[t]
        out[t, valid] = (joints_seq[t, valid] - center) / torso
    return out


NTU_BONES = [
    (0, 1), (1, 20), (2, 20), (3, 2), (4, 20), (5, 4), (6, 5), (7, 6),
    (8, 20), (9, 8), (10, 9), (11, 10), (12, 0), (13, 12), (14, 13),
    (15, 14), (16, 0), (17, 16), (18, 17), (19, 18), (21, 22), (22, 7),
    (23, 24), (24, 11),
]

_JOINT_COLOR_OK = (60, 200, 60)     # BGR green -- detected with good confidence
_JOINT_COLOR_MISSING = (50, 50, 230)  # BGR red -- below visibility threshold
_BONE_COLOR = (230, 180, 60)        # BGR light blue


def _frame_joints_pixel(landmarks, width, height):
    """Same joint layout as _extract_frame_joints, but in pixel coordinates
    (for drawing on the original frame) instead of the model's normalized
    coordinate space."""
    px = {}
    missing = set()

    for ntu_idx, mp_idx in _DIRECT_MAP.items():
        lm = landmarks[mp_idx]
        vis = lm.visibility if lm.visibility is not None else 0.0
        px[ntu_idx] = (lm.x * width, lm.y * height)
        if vis < VISIBILITY_THRESHOLD:
            missing.add(ntu_idx)

    l_sh, r_sh = landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]
    l_hip, r_hip = landmarks[LEFT_HIP], landmarks[RIGHT_HIP]
    shoulders_ok = l_sh.visibility >= VISIBILITY_THRESHOLD and r_sh.visibility >= VISIBILITY_THRESHOLD
    hips_ok = l_hip.visibility >= VISIBILITY_THRESHOLD and r_hip.visibility >= VISIBILITY_THRESHOLD

    if shoulders_ok:
        sm = ((l_sh.x + r_sh.x) / 2 * width, (l_sh.y + r_sh.y) / 2 * height)
        px[2] = sm
        px[20] = sm
    else:
        missing.update([2, 20])

    if hips_ok:
        hm = ((l_hip.x + r_hip.x) / 2 * width, (l_hip.y + r_hip.y) / 2 * height)
        px[0] = hm
    else:
        missing.add(0)

    if shoulders_ok and hips_ok:
        px[1] = ((px[20][0] + px[0][0]) / 2, (px[20][1] + px[0][1]) / 2)
    else:
        missing.add(1)

    return px, missing


def render_skeleton_video(video_path, output_path):
    """Re-runs pose detection over the video and writes a copy with the
    25-joint NTU skeleton (dots + bone lines) drawn on every frame -- lets
    the dashboard show exactly what the model's input skeleton looked like,
    and which joints MediaPipe couldn't confidently detect (drawn red).

    Encodes via imageio/ffmpeg (libx264) rather than cv2.VideoWriter --
    this machine's OpenCV build has no working H.264/MPEG4 encoder backend
    (VideoWriter.isOpened() is False for both 'avc1' and 'mp4v'), which
    silently produced huge, unplayable files. ffmpeg is installed system-wide
    and bundled via the imageio-ffmpeg package, so this is reliable."""
    landmarker = _get_landmarker()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = imageio.get_writer(output_path, fps=fps, codec="libx264", pixelformat="yuv420p")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            if result.pose_landmarks:
                joints_px, missing = _frame_joints_pixel(result.pose_landmarks[0], width, height)
                for a, b in NTU_BONES:
                    if a in joints_px and b in joints_px:
                        pa = (int(joints_px[a][0]), int(joints_px[a][1]))
                        pb = (int(joints_px[b][0]), int(joints_px[b][1]))
                        cv2.line(frame, pa, pb, _BONE_COLOR, 2, cv2.LINE_AA)
                for j, (x, y) in joints_px.items():
                    color = _JOINT_COLOR_MISSING if j in missing else _JOINT_COLOR_OK
                    cv2.circle(frame, (int(x), int(y)), 4, color, -1, cv2.LINE_AA)

            writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
        writer.close()


def extract_raw_sequence(video_path):
    """
    Runs MediaPipe PoseLandmarker over every frame of video_path and maps
    to the 25-joint NTU layout -- the expensive, one-time-per-video part
    (no resampling yet, so multiple windows can be cut from the result
    without re-running pose detection for each one).

    Returns:
        joints_seq: float32 array (T, NUM_JOINTS, NUM_CHANNELS), normalized
        mask_seq: bool array (T, NUM_JOINTS) -- True = joint not reliably
                  detected in that frame
    """
    landmarker = _get_landmarker()
    cap = cv2.VideoCapture(video_path)

    frames_joints, frames_mask = [], []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if not result.pose_landmarks:
            frames_joints.append(np.zeros((NUM_JOINTS, NUM_CHANNELS), dtype=np.float32))
            frames_mask.append(np.ones(NUM_JOINTS, dtype=bool))
            continue
        joints, missing = _extract_frame_joints(result.pose_landmarks[0])
        frames_joints.append(joints)
        frames_mask.append(missing)
    cap.release()

    if not frames_joints:
        raise ValueError(f"No frames could be read from {video_path}")

    joints_seq = np.stack(frames_joints)  # (T, V, C)
    mask_seq = np.stack(frames_mask)      # (T, V)
    joints_seq = _normalize(joints_seq, mask_seq)
    return joints_seq, mask_seq


def resample_window(joints_seq, mask_seq, start, end, clip_len=30):
    """Cuts [start:end) out of the full per-frame sequence and resamples
    it to a fixed clip_len, the same way NTU60Dataset does (uniform
    sampling / last-frame padding). Returns (clip (C,clip_len,V), mask)."""
    joints_seq = joints_seq[start:end]
    mask_seq = mask_seq[start:end]

    T = joints_seq.shape[0]
    if T < clip_len:
        pad_j = np.tile(joints_seq[-1:], (clip_len - T, 1, 1))
        pad_m = np.tile(mask_seq[-1:], (clip_len - T, 1))
        joints_seq = np.concatenate([joints_seq, pad_j], axis=0)
        mask_seq = np.concatenate([mask_seq, pad_m], axis=0)
    elif T > clip_len:
        idx = np.linspace(0, T - 1, clip_len).astype(int)
        joints_seq = joints_seq[idx]
        mask_seq = mask_seq[idx]

    clip = joints_seq.transpose(2, 0, 1)  # (T,V,C) -> (C,T,V)
    return clip.astype(np.float32), mask_seq


def extract_skeleton(video_path, clip_len=30):
    """Convenience wrapper: extract + resample the WHOLE video as one
    window (original single-clip behavior, still used by anything that
    wants the simple path)."""
    joints_seq, mask_seq = extract_raw_sequence(video_path)
    return resample_window(joints_seq, mask_seq, 0, joints_seq.shape[0], clip_len)


def extract_skeleton_windows(video_path, clip_len=30, window_seconds=3.0, num_windows=5):
    """
    Multi-window version for long real-world videos: NTU60's training
    clips are short (a few seconds of one repeated action), but a real
    uploaded video can run much longer with incidental, non-action
    motion padding the real action out. Sampling one clip_len window
    uniformly across the WHOLE video dilutes the actual action signal.
    Instead, cut several overlapping ~window_seconds windows spread
    across the video and let the caller vote/average across them -- at
    least one window should land on a clean segment of the real action.

    Returns a list of (clip, mask) tuples, one per window.
    """
    joints_seq, mask_seq = extract_raw_sequence(video_path)
    T = joints_seq.shape[0]

    fps = 25.0  # a reasonable default; exact value doesn't matter much here,
    # window_seconds just needs to be in the right ballpark vs NTU60's clips
    window_frames = max(int(window_seconds * fps), clip_len)

    if T <= window_frames:
        # Short enough already -- one window covering everything.
        starts = [0]
        window_frames = T
    else:
        starts = np.linspace(0, T - window_frames, num_windows).astype(int)

    windows = []
    for s in starts:
        clip, mask = resample_window(joints_seq, mask_seq, s, s + window_frames, clip_len)
        windows.append((clip, mask))
    return windows

"""
Python backend for the dashboard.

Serves the static mockup.html as-is, and runs the real pipeline behind
/analyze: uploaded video -> MediaPipe pose extraction -> compute-selective
joint recovery -> trained ST-GCN model -> predicted action + confidence.

Usage:
    python server.py
    then open http://127.0.0.1:5000
"""

import os
import pickle
import sys
import tempfile
import uuid

import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory

DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(DASHBOARD_DIR)
sys.path.insert(0, REPO_ROOT)

from src.pose_extraction import extract_skeleton_windows, render_skeleton_video
from src.recovery_selective import recover_selective
from src.models.st_gcn import STGCN
from src.datasets.ntu60 import NUM_CLASSES
from src.action_labels import NTU60_ACTIONS
from src.skeleton_layout import JOINT_NAMES

CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoints", "st_gcn_baseline.pt")
# Validation accuracy of whichever checkpoint is currently loaded -- update
# this constant when a newly retrained checkpoint is dropped in, since the
# model file itself doesn't carry this number.
CHECKPOINT_VAL_ACC = 0.763

PROCESSED_DIR = os.path.join(DASHBOARD_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

app = Flask(__name__)

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = STGCN(num_classes=NUM_CLASSES).to(_device)
_model_is_trained = False
try:
    _model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=_device))
    _model_is_trained = True
except Exception as e:
    print(f"WARNING: could not load {CHECKPOINT_PATH} ({e}). "
          f"Running with randomly-initialized weights -- predictions "
          f"will be meaningless until a real checkpoint is dropped in "
          f"at this path.")
_model.eval()


@app.route("/")
def index():
    return send_from_directory(DASHBOARD_DIR, "index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    video = request.files.get("video")
    if video is None:
        return jsonify({"error": "No video uploaded"}), 400

    suffix = os.path.splitext(video.filename)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        video.save(tmp.name)
        tmp_path = tmp.name

    skeleton_filename = f"{uuid.uuid4().hex}.mp4"
    skeleton_path = os.path.join(PROCESSED_DIR, skeleton_filename)

    try:
        windows = extract_skeleton_windows(tmp_path)
        render_skeleton_video(tmp_path, skeleton_path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass  # Windows can briefly hold the file open; not worth failing the request over

    # Multi-window scan: a real uploaded video can run much longer than
    # NTU60's short training clips, so most windows will land on "nothing
    # happening yet" or "action already over" -- averaging them together
    # (the old approach) blends a few confident windows with many unsure
    # ones and drags the answer toward noise. Instead, run every window
    # through the model and trust whichever single window the model was
    # MOST confident about -- that's the one most likely to have landed
    # squarely on the real action.
    per_window = []  # (probs, recovered, stats, mask)
    with torch.no_grad():
        for clip, mask in windows:
            clip_t = torch.from_numpy(clip).float()
            recovered, stats = recover_selective(clip_t, mask)
            logits = _model(recovered.unsqueeze(0).to(_device))
            probs = torch.softmax(logits, dim=1)[0]
            per_window.append((probs, recovered, stats, mask))

    best_probs, best_recovered, best_stats, best_mask = max(per_window, key=lambda w: float(w[0].max()))
    pred_idx = int(best_probs.argmax())
    confidence = float(best_probs[pred_idx])

    # Per-joint missing breakdown for the window the model actually used --
    # which specific joints (by name) were undetected, and in how many of
    # that window's frames, before recovery filled them in.
    total_frames = best_mask.shape[0]
    missing_joints = [
        {
            "joint": JOINT_NAMES[v],
            "frames_missing": int(best_mask[:, v].sum()),
            "total_frames": total_frames,
        }
        for v in range(len(JOINT_NAMES))
        if best_mask[:, v].any()
    ]
    missing_joints.sort(key=lambda j: j["frames_missing"], reverse=True)

    return jsonify({
        "action": NTU60_ACTIONS[pred_idx],
        "accuracy": CHECKPOINT_VAL_ACC if _model_is_trained else 0.0,
        "confidence": confidence,
        "joints_recovered": best_stats["mirrored"] + best_stats["interpolated"],
        "missing_joints": missing_joints,
        "missing_mask": best_mask.tolist(),  # (T, V) bool -- which joints were missing, per frame
        "model_is_trained": _model_is_trained,
        "skeleton_video_url": f"/processed/{skeleton_filename}",
        "sample_joints": best_recovered.permute(1, 2, 0).tolist(),  # (C,T,V) -> (T,V,C)
        "num_windows": len(windows),
    })


@app.route("/analyze_pkl", methods=["POST"])
def analyze_pkl():
    """Testing mode: upload TWO separate .pkl files -- one with the real,
    clean ground-truth clips (e.g. data/ntu60/demo.pkl), one with the same
    clips but some joints deliberately hidden (e.g. data/ntu60/demo_missing.pkl).
    Deliberately two separate files, not one file with the answer secretly
    embedded inside it -- so the comparison is visibly honest, not something
    the dashboard could just be reading off a hidden field.

    Clips are matched between the two files by their frame_dir name. Runs
    recovery on the missing file and reports, for every hidden joint-frame,
    the real value (from the truth file) vs. the recovered value -- proof
    of position accuracy, not just final action correctness."""
    truth_file = request.files.get("truth_pkl")
    missing_file = request.files.get("missing_pkl")
    if truth_file is None or missing_file is None:
        return jsonify({"error": "Please upload both the ground-truth pkl and the missing pkl"}), 400

    try:
        truth_data = pickle.load(truth_file)
        missing_data = pickle.load(missing_file)
    except Exception as e:
        return jsonify({"error": f"Could not read pkl file(s): {e}"}), 400

    truth_by_name = {ann["frame_dir"]: ann for ann in truth_data.get("annotations", [])}

    rows = []
    matched_clips = 0
    for ann in missing_data.get("annotations", []):
        if "missing_mask" not in ann:
            continue  # not a valid "missing" file -- no mask to know what was hidden

        clip_name = ann.get("frame_dir", "clip")
        truth_ann = truth_by_name.get(clip_name)
        if truth_ann is None:
            continue  # this clip isn't present in the uploaded ground-truth file

        matched_clips += 1
        occluded = ann["keypoint"][0].transpose(2, 0, 1)        # (T,V,C) -> (C,T,V)
        truth = truth_ann["keypoint"][0].transpose(2, 0, 1)
        mask = ann["missing_mask"]

        occluded_t = torch.from_numpy(occluded).float()
        recovered, stats = recover_selective(occluded_t, mask)

        T, V = mask.shape
        for t in range(T):
            for v in range(V):
                if not mask[t, v]:
                    continue
                real = truth[:, t, v].tolist()
                found = recovered[:, t, v].tolist()
                error = float(np.linalg.norm(np.array(found) - np.array(real)))
                rows.append({
                    "clip": clip_name,
                    "frame": t,
                    "joint": JOINT_NAMES[v],
                    "real": [round(x, 3) for x in real],
                    "found": [round(x, 3) for x in found],
                    "error": round(error, 4),
                })

    return jsonify({"rows": rows, "num_clips": matched_clips})


@app.route("/processed/<path:filename>")
def processed_video(filename):
    return send_from_directory(PROCESSED_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)

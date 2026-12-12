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
import sys
import tempfile
import uuid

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

CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoints", "st_gcn_baseline.pt")
# Validation accuracy of whichever checkpoint is currently loaded -- update
# this constant when a newly retrained checkpoint is dropped in, since the
# model file itself doesn't carry this number.
CHECKPOINT_VAL_ACC = 0.677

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

    # Multi-window voting: a real uploaded video can run much longer than
    # NTU60's short training clips, so one window uniformly sampled across
    # the whole thing dilutes the actual action with incidental motion.
    # Run every window through the model and average -- at least one
    # window should land cleanly on the real action.
    all_probs = []
    per_window = []  # (probs, recovered, stats) for picking a display window later
    with torch.no_grad():
        for clip, mask in windows:
            clip_t = torch.from_numpy(clip).float()
            recovered, stats = recover_selective(clip_t, mask)
            logits = _model(recovered.unsqueeze(0).to(_device))
            probs = torch.softmax(logits, dim=1)[0]
            all_probs.append(probs)
            per_window.append((probs, recovered, stats))

    avg_probs = torch.stack(all_probs).mean(dim=0)
    pred_idx = int(avg_probs.argmax())
    confidence = float(avg_probs[pred_idx])

    # For the debug displays (joint table, recovered-count), show whichever
    # window most strongly backed the winning class.
    _, best_recovered, best_stats = max(per_window, key=lambda w: float(w[0][pred_idx]))

    return jsonify({
        "action": NTU60_ACTIONS[pred_idx],
        "accuracy": CHECKPOINT_VAL_ACC if _model_is_trained else 0.0,
        "confidence": confidence,
        "joints_recovered": best_stats["mirrored"] + best_stats["interpolated"],
        "model_is_trained": _model_is_trained,
        "skeleton_video_url": f"/processed/{skeleton_filename}",
        "sample_joints": best_recovered.permute(1, 2, 0).tolist(),  # (C,T,V) -> (T,V,C)
        "num_windows": len(windows),
    })


@app.route("/processed/<path:filename>")
def processed_video(filename):
    return send_from_directory(PROCESSED_DIR, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

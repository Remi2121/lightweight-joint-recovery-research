# Human Action Recognition — Dashboard

A video-upload dashboard for the project's action-recognition demo: pose extraction (MediaPipe), compute-selective joint recovery, and the trained ST-GCN model, behind a static HTML frontend served by a small Flask backend.

## Run locally

1. Install Python 3.9 or newer.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the server:

   ```bash
   python server.py
   ```

5. Open http://127.0.0.1:5000

## Status

- `index.html` — the dashboard UI. Pixel-matched against the project's design reference.
- `server.py` — Flask backend. Serves the UI and runs the real pipeline behind `POST /analyze`: uploaded video -> `src/pose_extraction.py` -> `src/recovery_selective.py` -> the trained `STGCN` model -> predicted action + confidence.
- `app.py` — an earlier Gradio-based version of this UI, superseded by `index.html`/`server.py` (Gradio's own component styling kept fighting the intended design). Kept only for reference, not used.

**Known limitation:** the checkpoint at `checkpoints/st_gcn_baseline.pt` predates the real NTU60 training run and is incompatible with the current 60-class model (it was trained on 5 fake classes). Until a real checkpoint from a completed NTU60 training run is placed at that path, the server falls back to randomly-initialized weights and predictions are not meaningful — the server logs a warning on startup, and the API response includes `"model_is_trained": false` so the UI can flag this too.

import torch

from experiments.alphapose_wholebody.alphapose_wholebody_adapter import alphapose_wholebody_json_to_windows
from src.recovery_selective import recover_selective
from src.models.st_gcn import STGCN
from src.datasets.ntu60 import NUM_CLASSES
from src.action_labels import NTU60_ACTIONS

JSON_PATH = r"F:\Sem 7 - All\FYP\lightweight-joint-recovery-research\experiments\alphapose_wholebody\reading_01_wholebody.json"
CHECKPOINT = r"F:\Sem 7 - All\FYP\lightweight-joint-recovery-research\checkpoints\st_gcn_baseline.pt"
TRUE_LABEL = "reading"

device = torch.device("cpu")
model = STGCN(num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

windows = alphapose_wholebody_json_to_windows(JSON_PATH)
print(f"Got {len(windows)} window(s) from AlphaPose wholebody JSON")

best = None
for i, (clip, mask) in enumerate(windows):
    clip_t = torch.from_numpy(clip).float()
    recovered, stats = recover_selective(clip_t, mask)
    with torch.no_grad():
        logits = model(recovered.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)[0]
    pred = int(probs.argmax())
    conf = float(probs[pred])
    pred_name = NTU60_ACTIONS[pred]
    print(f"[window {i}] predicted={pred_name!r} confidence={conf:.1%}")
    if best is None or conf > best[1]:
        best = (pred, conf)

pred_idx, conf = best
pred_name = NTU60_ACTIONS[pred_idx]
match = "MATCH" if pred_name == TRUE_LABEL else "MISMATCH"
print(f"\nFinal predicted: {pred_name!r} (confidence {conf:.1%}) vs True: {TRUE_LABEL!r} -> {match}")

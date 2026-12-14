import os
import re
import shutil
import sys
import time
import zipfile

import torch

from src.pose_extraction import extract_skeleton_windows
from src.recovery_selective import recover_selective
from src.models.st_gcn import STGCN
from src.datasets.ntu60 import NUM_CLASSES

ZIP_PATH = r"C:\Users\Remiiii\Downloads\nturgbd_rgb_s001.zip"
WORK_DIR = r"F:\Sem 7 - All\FYP\datasets\work"
NOTWORK_DIR = r"F:\Sem 7 - All\FYP\datasets\not_work"
TMP_DIR = r"F:\Sem 7 - All\FYP\datasets\_tmp_extract"
CHECKPOINT = r"F:\Sem 7 - All\FYP\lightweight-joint-recovery-research\checkpoints\st_gcn_baseline.pt"

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None

os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(NOTWORK_DIR, exist_ok=True)

device = torch.device("cpu")
model = STGCN(num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()

z = zipfile.ZipFile(ZIP_PATH)
names = z.namelist()

targets = []
pattern = re.compile(r"S(\d+)C(\d+)P(\d+)R(\d+)A(\d+)_rgb\.avi")
for n in names:
    m = pattern.search(n)
    if not m:
        continue
    S, C, P, R, A = map(int, m.groups())
    if R != 1:
        continue
    if A > 49:
        continue
    targets.append((n, A))

print(f"Total single-person, rep-1 targets available: {len(targets)}", flush=True)

already_done = set(os.listdir(WORK_DIR)) | set(os.listdir(NOTWORK_DIR))
targets = [t for t in targets if os.path.basename(t[0]) not in already_done]
print(f"Remaining after skipping already-done: {len(targets)}", flush=True)

if LIMIT:
    targets = targets[:LIMIT]
    print(f"LIMIT set, processing only {len(targets)}", flush=True)

correct, total = 0, 0
start = time.time()
for i, (name, action_idx) in enumerate(targets):
    base = os.path.basename(name)
    tmp_path = os.path.join(TMP_DIR, base)
    with open(tmp_path, "wb") as f:
        f.write(z.read(name))

    try:
        windows = extract_skeleton_windows(tmp_path)
        best = None
        for clip, mask in windows:
            clip_t = torch.from_numpy(clip).float()
            recovered, stats = recover_selective(clip_t, mask)
            with torch.no_grad():
                logits = model(recovered.unsqueeze(0))
                probs = torch.softmax(logits, dim=1)[0]
            pred = int(probs.argmax())
            conf = float(probs[pred])
            if best is None or conf > best[1]:
                best = (pred, conf)
        pred_idx = best[0]
        true_idx = action_idx - 1
        is_correct = pred_idx == true_idx
    except Exception as e:
        print(f"ERROR on {base}: {e}", flush=True)
        is_correct = False

    dest_dir = WORK_DIR if is_correct else NOTWORK_DIR
    shutil.move(tmp_path, os.path.join(dest_dir, base))

    total += 1
    correct += int(is_correct)
    elapsed = time.time() - start
    avg = elapsed / total
    print(f"[{i+1}/{len(targets)}] {base} correct={is_correct} "
          f"running_acc={correct/total:.1%} avg_sec_per_clip={avg:.1f}", flush=True)

print(f"DONE. {correct}/{total} correct ({correct/max(total,1):.1%}). "
      f"Total time: {(time.time()-start)/60:.1f} min", flush=True)

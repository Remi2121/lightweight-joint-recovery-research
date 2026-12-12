"""
Step 6 of the research plan: measure how much accuracy is lost when
joints go missing, and how much each recovery method wins back, on
real NTU60 validation clips. This produces the core result the whole
research compares against STSc-GCN's published numbers (Step 7).

Compares four conditions on the same held-out clips:
    1. clean                     -- no occlusion (upper bound)
    2. occluded                  -- synthetic occlusion, no recovery (lower bound)
    3. occluded+naive-recovery    -- synthetic occlusion, plain temporal interpolation
    4. occluded+selective-recovery -- synthetic occlusion, this research's
                                       compute-selective recovery (recovery_selective.py)

Usage:
    python -m src.evaluate_occlusion --pkl-path data/ntu60/ntu60_3danno.pkl \
        --checkpoint checkpoints/st_gcn_baseline.pt
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.ntu60 import NTU60Dataset, NUM_CLASSES
from src.models.st_gcn import STGCN
from src.occlusion import occlude_bursty, missing_rate
from src.recovery_baseline import recover_temporal_interpolation
from src.recovery_selective import recover_selective


def run_condition(model, loader, device, mode, rng):
    correct, seen = 0, 0
    rates = []
    with torch.no_grad():
        for clips, labels in loader:
            clips, labels = clips.to(device), labels.to(device)

            if mode != "clean":
                occluded_batch = []
                for i in range(clips.size(0)):
                    occluded, mask = occlude_bursty(clips[i].cpu(), rng=rng)
                    rates.append(missing_rate(mask))
                    if mode == "occluded+naive-recovery":
                        occluded = recover_temporal_interpolation(occluded, mask)
                    elif mode == "occluded+selective-recovery":
                        occluded, _ = recover_selective(occluded, mask)
                    occluded_batch.append(occluded)
                clips = torch.stack(occluded_batch).to(device)

            logits = model(clips)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += clips.size(0)

    acc = correct / max(seen, 1)
    avg_missing = float(np.mean(rates)) if rates else 0.0
    return acc, avg_missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl-path", default="data/ntu60/ntu60_3danno.pkl")
    parser.add_argument("--split", default="xsub_val", help="xsub_val / xview_val / xset_val")
    parser.add_argument("--clip-len", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--checkpoint", default="checkpoints/st_gcn_baseline.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    rng = np.random.default_rng(args.seed)

    dataset = NTU60Dataset(args.pkl_path, split=args.split, clip_len=args.clip_len)
    print(f"Loaded {len(dataset)} clips from split '{args.split}'")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = STGCN(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    print(f"{'Condition':<28} {'Accuracy':>10} {'Avg. missing rate':>20}")
    for mode in ["clean", "occluded", "occluded+naive-recovery", "occluded+selective-recovery"]:
        acc, missing = run_condition(model, loader, device, mode, rng)
        print(f"{mode:<28} {acc:>10.3f} {missing:>20.1%}")


if __name__ == "__main__":
    main()

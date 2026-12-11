"""
Step 1 of the research plan: get a working ST-GCN baseline trained on
real NTU RGB+D 60 data. Nothing about joint recovery happens here yet --
this just proves the data -> model -> prediction pipeline works end to end.

Usage:
    python -m src.train --pkl-path data/ntu60/ntu60_3danno.pkl --split xsub_train --epochs 30
"""

import argparse
import os
import shutil

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.ntu60 import NTU60Dataset, NUM_CLASSES
from src.models.st_gcn import STGCN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl-path", default="data/ntu60/ntu60_3danno.pkl")
    parser.add_argument("--split", default="xsub_train", help="xsub_train / xview_train / xset_train")
    parser.add_argument("--clip-len", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--checkpoint", default="checkpoints/st_gcn_baseline.pt")
    parser.add_argument("--drive-copy-path", default=None,
                         help="if set, copy the checkpoint here every time a new best is saved "
                              "(e.g. a Google Drive path in Colab) -- survives a runtime disconnect "
                              "that would otherwise wipe the local checkpoint between epochs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    val_split = args.split.replace("train", "val")
    train_set = NTU60Dataset(args.pkl_path, split=args.split, clip_len=args.clip_len, augment=True)
    val_set = NTU60Dataset(args.pkl_path, split=val_split, clip_len=args.clip_len)
    print(f"Loaded {len(train_set)} train clips / {len(val_set)} val clips, {NUM_CLASSES} action classes")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = STGCN(num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    # Two drops instead of one, spaced for a longer 80-epoch run (the old
    # single drop at epoch 10 left the remaining epochs training at a flat,
    # already-low LR with little room left to keep improving).
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[30, 60], gamma=0.1)
    criterion = torch.nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        total_loss, total_correct, total_seen = 0.0, 0, 0
        for clips, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            clips, labels = clips.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(clips)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * clips.size(0)
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_seen += clips.size(0)

        scheduler.step()
        train_acc = total_correct / max(total_seen, 1)

        model.eval()
        val_correct, val_seen = 0, 0
        with torch.no_grad():
            for clips, labels in val_loader:
                clips, labels = clips.to(device), labels.to(device)
                logits = model(clips)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_seen += clips.size(0)
        val_acc = val_correct / max(val_seen, 1)

        print(f"Epoch {epoch+1}: train_loss={total_loss/max(total_seen,1):.4f} "
              f"train_acc={train_acc:.3f} val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.checkpoint)
            print(f"  -> saved new best checkpoint ({val_acc:.3f}) to {args.checkpoint}")
            if args.drive_copy_path:
                shutil.copy(args.checkpoint, args.drive_copy_path)
                print(f"  -> also copied to {args.drive_copy_path}")

    print(f"Done. Best val accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()

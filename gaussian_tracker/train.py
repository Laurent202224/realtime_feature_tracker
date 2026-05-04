"""
Training script for HomographyNet on Ellis Island dataset.

Usage:
  # Overfit test (should reach near-zero loss)
  python gaussian_tracker/train.py --overfit_test --num_samples 10 --epochs 200

  # Full training
  python gaussian_tracker/train.py --epochs 50 --batch_size 8 --lr 1e-4
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from gaussian_tracker.dataset import EllisIslandDataset
from gaussian_tracker.model import HomographyNet


def compute_mace(pred_offset: torch.Tensor, gt_offset: torch.Tensor, size: int = 256) -> torch.Tensor:
    """
    Mean Average Corner Error — average L2 distance between
    predicted and GT warped corner positions (in pixels).

    Args:
        pred_offset: (B, 8) predicted offsets
        gt_offset: (B, 8) ground truth offsets
        size: feature map size (for corner definitions)
    Returns:
        (B,) MACE per sample
    """
    corners = torch.tensor([
        [0, 0], [size, 0], [size, size], [0, size]
    ], dtype=torch.float32, device=pred_offset.device)  # (4, 2)

    pred_warped = corners.unsqueeze(0) + pred_offset.reshape(-1, 4, 2)  # (B, 4, 2)
    gt_warped = corners.unsqueeze(0) + gt_offset.reshape(-1, 4, 2)      # (B, 4, 2)

    corner_errors = torch.norm(pred_warped - gt_warped, dim=2)  # (B, 4)
    return corner_errors.mean(dim=1)  # (B,)


# Normalize offsets to [-1, 1] range so the model predicts manageable values.
# The model predicts offset/OFFSET_SCALE; we multiply back for MACE.
OFFSET_SCALE = 256.0


def collate_fn(batch):
    """Stack feature maps A and B into a single (B, 128, 256, 256) tensor."""
    feat_a_list, feat_b_list, offset_list = zip(*batch)
    feat_a = torch.stack(feat_a_list)  # (B, 64, 256, 256)
    feat_b = torch.stack(feat_b_list)  # (B, 64, 256, 256)
    x = torch.cat([feat_a, feat_b], dim=1)  # (B, 128, 256, 256)
    offsets = torch.stack(offset_list)       # (B, 8)
    return x, offsets


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_mace = 0.0
    n = 0

    for x, gt_offset in loader:
        x = x.to(device)
        gt_offset = gt_offset.to(device)
        gt_norm = gt_offset / OFFSET_SCALE

        pred_norm = model(x)
        loss = criterion(pred_norm, gt_norm)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        with torch.no_grad():
            pred_offset = pred_norm * OFFSET_SCALE
            mace = compute_mace(pred_offset, gt_offset).sum().item()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_mace += mace
        n += bs

    return total_loss / n, total_mace / n


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_mace = 0.0
    n = 0

    for x, gt_offset in loader:
        x = x.to(device)
        gt_offset = gt_offset.to(device)
        gt_norm = gt_offset / OFFSET_SCALE

        pred_norm = model(x)
        loss = criterion(pred_norm, gt_norm)
        pred_offset = pred_norm * OFFSET_SCALE
        mace = compute_mace(pred_offset, gt_offset).sum().item()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_mace += mace
        n += bs

    return total_loss / n, total_mace / n


def main():
    parser = argparse.ArgumentParser(description="Train HomographyNet")
    parser.add_argument("--data_root", type=str, default="datasets/")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/homography_net")
    parser.add_argument("--overfit_test", action="store_true",
                        help="Overfit on a tiny subset to verify training works")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of samples for overfit test")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_offset", type=float, default=0.0,
                        help="Filter pairs with MACE > this (0 = no filter)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Dataset
    print("Loading dataset...")
    if args.overfit_test:
        ds = EllisIslandDataset(args.data_root, split="all")
        ds = Subset(ds, list(range(min(args.num_samples, len(ds)))))
        train_loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)),
                                  shuffle=True, collate_fn=collate_fn,
                                  num_workers=args.num_workers)
        val_loader = train_loader  # overfit: validate on same data
        print(f"Overfit test: {len(ds)} samples")
    else:
        train_ds = EllisIslandDataset(args.data_root, split="train")
        val_ds = EllisIslandDataset(args.data_root, split="val")

        # Optional: filter extreme offsets
        if args.max_offset > 0:
            print(f"Filtering pairs with max corner offset > {args.max_offset} px...")
            for ds_name, ds_obj in [("training", train_ds), ("val", val_ds)]:
                filtered_pairs = []
                for i in range(len(ds_obj)):
                    _, _, offset = ds_obj[i]
                    max_disp = offset.reshape(4, 2).norm(dim=1).max().item()
                    if max_disp <= args.max_offset:
                        filtered_pairs.append(i)
                print(f"  Kept {len(filtered_pairs)}/{len(ds_obj)} {ds_name} pairs")
                if ds_name == "training":
                    train_ds = Subset(ds_obj, filtered_pairs)
                else:
                    val_ds = Subset(ds_obj, filtered_pairs)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=collate_fn,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                                shuffle=False, collate_fn=collate_fn,
                                num_workers=args.num_workers, pin_memory=True)
        print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # Model
    model = HomographyNet(in_channels=128).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model params: {param_count:,}")

    # Training setup
    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    warmup_epochs = min(5, args.epochs // 10)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - warmup_epochs, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs])

    best_val_mace = float("inf")
    history = []

    print(f"\nTraining for {args.epochs} epochs...")
    print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train MACE':>10} | {'Val Loss':>10} | {'Val MACE':>10} | {'LR':>10} | {'Time':>6}")
    print("-" * 75)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_mace = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_mace = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        print(f"{epoch:5d} | {train_loss:10.4f} | {train_mace:10.2f} | {val_loss:10.4f} | {val_mace:10.2f} | {lr:10.6f} | {elapsed:5.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mace": train_mace,
            "val_loss": val_loss,
            "val_mace": val_mace,
            "lr": lr,
        })

        # Save best model
        if val_mace < best_val_mace:
            best_val_mace = val_mace
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_mace": val_mace,
                "val_loss": val_loss,
            }, os.path.join(args.checkpoint_dir, "best_model.pt"))

        # Save latest
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_mace": val_mace,
            "val_loss": val_loss,
        }, os.path.join(args.checkpoint_dir, "latest_model.pt"))

    # Save history
    with open(os.path.join(args.checkpoint_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val MACE: {best_val_mace:.2f} px")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()

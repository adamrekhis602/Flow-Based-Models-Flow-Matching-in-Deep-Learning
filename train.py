"""
train.py — Flow Matching Training on MNIST

Algorithm (Conditional Flow Matching):
  1. Sample x1 ~ P_data  (real digit image, flattened)
  2. Sample x0 ~ N(0, I)  (Gaussian noise)
  3. Sample t  ~ Uniform[0, 1]
  4. Interpolate: x_t = (1-t)*x0 + t*x1
  5. Target velocity: u_t = x1 - x0  (constant, straight-line path)
  6. Predict: v_theta(x_t, t)
  7. Loss: MSE(v_theta, u_t)

Run:
    python train.py
    python train.py --epochs 300 --batch-size 512 --model resnet
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_mnist_loaders
from model import FlowMatchingMLP, FlowMatchingResNet
from utils import save_checkpoint, load_checkpoint, count_parameters


def parse_args():
    p = argparse.ArgumentParser(description="Flow Matching — MNIST Training")
    p.add_argument("--epochs",      type=int,   default=500)
    p.add_argument("--batch-size",  type=int,   default=256)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--model",       type=str,   default="mlp",
                   choices=["mlp", "resnet"],
                   help="'mlp' = simple baseline, 'resnet' = better quality")
    p.add_argument("--resume",      type=str,   default=None,
                   help="Path to checkpoint to resume from")
    p.add_argument("--save-dir",    type=str,   default="results")
    p.add_argument("--log-every",   type=int,   default=50)
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, device):
    """Run one full epoch of Flow Matching training."""
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for x1, _ in loader:
        x1 = x1.to(device)                              # (B, 784) real data
        B  = x1.shape[0]

        # --- Sample noise and time ---
        x0 = torch.randn_like(x1)                       # (B, 784) Gaussian noise
        t  = torch.rand(B, 1, device=device)             # (B, 1)  time in [0,1]

        # --- Conditional Flow Matching interpolation ---
        x_t = (1.0 - t) * x0 + t * x1                  # (B, 784) interpolated
        u_t = x1 - x0                                   # (B, 784) target velocity

        # --- Predict and compute loss ---
        v_t  = model(x_t, t)                            # (B, 784) predicted velocity
        loss = F.mse_loss(v_t, u_t)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stability
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / n_batches


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # ── Device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Data ────────────────────────────────────────────────────────────────
    train_loader, _ = get_mnist_loaders(batch_size=args.batch_size)
    print(f"Train batches: {len(train_loader)}")

    # ── Model ───────────────────────────────────────────────────────────────
    if args.model == "mlp":
        model = FlowMatchingMLP().to(device)
    else:
        model = FlowMatchingResNet().to(device)

    print(f"Model: {args.model.upper()}  |  Parameters: {count_parameters(model):,}")

    # ── Optimizer + Scheduler ───────────────────────────────────────────────
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    start_epoch = 0
    history = {"loss": []}

    # ── Resume ──────────────────────────────────────────────────────────────
    if args.resume:
        start_epoch, history = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed from epoch {start_epoch}")

    # ── Training Loop ───────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("Starting Flow Matching Training")
    print("="*60)

    t0 = time.time()
    for epoch in range(start_epoch, args.epochs):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        history["loss"].append(loss)

        if (epoch + 1) % args.log_every == 0 or epoch == 0:
            elapsed = time.time() - t0
            lr_now  = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch [{epoch+1:>4}/{args.epochs}]  "
                f"Loss: {loss:.6f}  "
                f"LR: {lr_now:.2e}  "
                f"Time: {elapsed/60:.1f}min"
            )

        # Save checkpoint every 100 epochs
        if (epoch + 1) % 100 == 0:
            ckpt_path = os.path.join(args.save_dir, f"checkpoint_epoch{epoch+1}.pth")
            save_checkpoint(ckpt_path, model, optimizer, epoch + 1, history)

    # ── Save Final Model ────────────────────────────────────────────────────
    final_path = os.path.join(args.save_dir, "model_final.pth")
    save_checkpoint(final_path, model, optimizer, args.epochs, history)
    print(f"\nTraining complete! Model saved to: {final_path}")

    # Save loss history
    with open(os.path.join(args.save_dir, "metrics.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Loss history saved to: {args.save_dir}/metrics.json")


if __name__ == "__main__":
    main()

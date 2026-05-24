"""
utils.py — Helper functions for Flow Matching project.

Includes:
- Checkpoint save/load
- Parameter counting
- Loss curve plotting
- FID score (simplified via torch-fidelity if installed)
"""

import json
import os
from typing import Tuple

import torch
import matplotlib.pyplot as plt


# ── Checkpoint Management ────────────────────────────────────────────────────

def save_checkpoint(path: str, model, optimizer, epoch: int, history: dict):
    """Save model + optimizer state + training history."""
    torch.save({
        "epoch":      epoch,
        "model":      model.state_dict(),
        "optimizer":  optimizer.state_dict(),
        "history":    history,
    }, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(path: str, model, optimizer) -> Tuple[int, dict]:
    """Load checkpoint into model and optimizer. Returns (start_epoch, history)."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["epoch"], ckpt.get("history", {"loss": []})


def load_model_only(path: str, model):
    """Load only model weights (for inference)."""
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()


# ── Model Info ───────────────────────────────────────────────────────────────

def count_parameters(model) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Visualization ────────────────────────────────────────────────────────────

def plot_loss_curve(metrics_path: str, save_path: str = None):
    """Plot training loss curve from metrics.json."""
    with open(metrics_path) as f:
        history = json.load(f)

    losses = history["loss"]
    epochs = list(range(1, len(losses) + 1))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(epochs, losses, color="#00B4D8", linewidth=1.5, label="Train Loss (MSE)")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_title("Flow Matching — Training Loss Curve", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Annotate final loss
    ax.annotate(
        f"Final: {losses[-1]:.4f}",
        xy=(epochs[-1], losses[-1]),
        xytext=(-60, 15), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="gray"),
        fontsize=10, color="#0077B6"
    )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Loss curve saved: {save_path}")
    else:
        plt.show()
    plt.close()


def plot_interpolation(model, device, save_path: str, n_steps: int = 8):
    """
    Visualize latent space interpolation between two generated samples.
    Shows how the model smoothly transitions between different digit styles.
    """
    model.eval()
    with torch.no_grad():
        z1 = torch.randn(1, 784, device=device)
        z2 = torch.randn(1, 784, device=device)

        fig, axes = plt.subplots(1, n_steps + 1, figsize=((n_steps + 1) * 1.5, 2))
        fig.suptitle("Latent Space Interpolation", fontsize=12)

        from inference import euler_solve

        for i, alpha in enumerate([i / n_steps for i in range(n_steps + 1)]):
            z_interp = (1 - alpha) * z1 + alpha * z2
            x = euler_solve(model, z_interp, n_steps=50, device=device)
            img = x.cpu().view(28, 28).clamp(-1, 1)
            img = (img + 1) / 2
            axes[i].imshow(img.numpy(), cmap="gray")
            axes[i].axis("off")
            axes[i].set_title(f"α={alpha:.1f}", fontsize=8)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Interpolation saved: {save_path}")


# ── FID Evaluation (requires torch-fidelity) ─────────────────────────────────

def compute_fid(real_dir: str, fake_dir: str) -> float:
    """
    Compute FID score between real and generated images.
    Requires: pip install torch-fidelity

    Args:
        real_dir: directory of real PNG images
        fake_dir: directory of generated PNG images
    Returns:
        FID score (lower is better)
    """
    try:
        from torch_fidelity import calculate_metrics
        metrics = calculate_metrics(
            input1=real_dir,
            input2=fake_dir,
            fid=True,
            verbose=False
        )
        return metrics["frechet_inception_distance"]
    except ImportError:
        print("torch-fidelity not installed. Run: pip install torch-fidelity")
        return -1.0


def save_samples_as_png(samples: torch.Tensor, out_dir: str):
    """Save each generated sample as a separate PNG (required for FID computation)."""
    from PIL import Image
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    imgs = samples.cpu().clamp(-1, 1)
    imgs = ((imgs + 1) / 2 * 255).byte()
    imgs = imgs.view(-1, 28, 28).numpy()

    for i, img in enumerate(imgs):
        Image.fromarray(img, mode="L").save(os.path.join(out_dir, f"{i:05d}.png"))
    print(f"Saved {len(imgs)} PNGs to {out_dir}")

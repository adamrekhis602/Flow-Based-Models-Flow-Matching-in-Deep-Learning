"""
inference.py — Generate MNIST images using a trained Flow Matching model.

Inference = ODE solving:
    dx/dt = v_θ(x_t, t),   x(0) ~ N(0, I)
    Integrate from t=0 to t=1 using Euler method or RK4.

Run:
    python inference.py --checkpoint results/model_final.pth
    python inference.py --checkpoint results/model_final.pth --steps 100 --n-samples 64
"""

import argparse
import os

import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from model import FlowMatchingMLP, FlowMatchingResNet
from utils import load_model_only


def euler_solve(model, x0: torch.Tensor, n_steps: int = 50, device="cpu") -> torch.Tensor:
    """
    Simple Euler ODE integration.

    x_{t+dt} = x_t + dt * v_θ(x_t, t)

    Args:
        model:   trained Flow Matching network
        x0:      (B, D) initial noise
        n_steps: number of integration steps (more = smoother, slower)
    Returns:
        x1: (B, D) generated samples
    """
    model.eval()
    x = x0.clone().to(device)
    dt = 1.0 / n_steps

    with torch.no_grad():
        for i in range(n_steps):
            t_val = i * dt
            t = torch.full((x.shape[0], 1), t_val, device=device)
            v = model(x, t)
            x = x + dt * v

    return x


def rk4_solve(model, x0: torch.Tensor, n_steps: int = 50, device="cpu") -> torch.Tensor:
    """
    4th-order Runge-Kutta ODE integration (more accurate than Euler).
    Recommended for higher quality generation.
    """
    model.eval()
    x = x0.clone().to(device)
    dt = 1.0 / n_steps

    with torch.no_grad():
        for i in range(n_steps):
            t_val = i * dt
            t0 = torch.full((x.shape[0], 1), t_val,          device=device)
            t1 = torch.full((x.shape[0], 1), t_val + dt/2,   device=device)
            t2 = torch.full((x.shape[0], 1), t_val + dt,     device=device)

            k1 = model(x,              t0)
            k2 = model(x + dt/2 * k1, t1)
            k3 = model(x + dt/2 * k2, t1)
            k4 = model(x + dt   * k3, t2)

            x = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    return x


def generate_samples(model, n_samples: int = 64, n_steps: int = 50,
                     solver: str = "euler", device: str = "cpu") -> torch.Tensor:
    """Generate n_samples digit images."""
    x0 = torch.randn(n_samples, 784, device=device)
    fn = euler_solve if solver == "euler" else rk4_solve
    return fn(model, x0, n_steps, device)


def plot_grid(samples: torch.Tensor, path: str, nrow: int = 8, title: str = "Generated Digits"):
    """Save a grid of generated MNIST images."""
    imgs = samples.cpu().clamp(-1, 1)           # clip to valid range
    imgs = (imgs + 1) / 2                       # [-1,1] → [0,1]
    imgs = imgs.view(-1, 28, 28).numpy()

    n = len(imgs)
    ncol = nrow
    nrow_actual = (n + ncol - 1) // ncol

    fig, axes = plt.subplots(nrow_actual, ncol, figsize=(ncol * 1.2, nrow_actual * 1.2))
    fig.suptitle(title, fontsize=14, y=1.02)

    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=1)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_trajectory(model, device, path: str, n_steps: int = 8):
    """Show the denoising trajectory: x0 (noise) → x1 (digit)."""
    model.eval()
    x0 = torch.randn(1, 784, device=device)     # single sample
    dt = 1.0 / n_steps
    snapshots = [x0.clone()]

    with torch.no_grad():
        x = x0.clone()
        for i in range(n_steps):
            t_val = i * dt
            t = torch.full((1, 1), t_val, device=device)
            v = model(x, t)
            x = x + dt * v
            snapshots.append(x.clone())

    fig, axes = plt.subplots(1, len(snapshots), figsize=(len(snapshots) * 1.5, 2))
    fig.suptitle("Generation Trajectory: Noise → Digit", fontsize=12)

    for ax, snap in zip(axes, snapshots):
        img = snap.cpu().view(28, 28).clamp(-1, 1)
        img = (img + 1) / 2
        ax.imshow(img.numpy(), cmap="gray")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Flow Matching — Inference")
    p.add_argument("--checkpoint", type=str, default="results/model_final.pth")
    p.add_argument("--model",      type=str, default="mlp", choices=["mlp", "resnet"])
    p.add_argument("--n-samples",  type=int, default=64)
    p.add_argument("--steps",      type=int, default=50)
    p.add_argument("--solver",     type=str, default="euler", choices=["euler", "rk4"])
    p.add_argument("--save-dir",   type=str, default="results/samples")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  Solver: {args.solver}  |  Steps: {args.steps}")

    # Load model
    if args.model == "mlp":
        model = FlowMatchingMLP().to(device)
    else:
        model = FlowMatchingResNet().to(device)

    load_model_only(args.checkpoint, model)
    print(f"Loaded checkpoint: {args.checkpoint}")

    # Generate samples
    print(f"Generating {args.n_samples} samples...")
    samples = generate_samples(model, args.n_samples, args.steps, args.solver, device)

    # Save grid
    grid_path = os.path.join(args.save_dir, "generated_grid.png")
    plot_grid(samples, grid_path, title=f"Flow Matching Generated Digits ({args.steps} steps)")

    # Save trajectory
    traj_path = os.path.join(args.save_dir, "trajectory.png")
    plot_trajectory(model, device, traj_path, n_steps=8)

    print(f"\nDone! Check {args.save_dir}/")


if __name__ == "__main__":
    main()

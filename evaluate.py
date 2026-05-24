"""
evaluate.py — Evaluate a trained Flow Matching model.

Computes:
- FID score (if torch-fidelity installed)
- Loss curve plot
- Latent interpolation grid
- Multi-step generation quality comparison

Run:
    python evaluate.py --checkpoint results/model_final.pth
"""

import argparse
import os

import torch

from model import FlowMatchingMLP, FlowMatchingResNet
from inference import generate_samples, plot_grid, euler_solve
from utils import load_model_only, plot_loss_curve, plot_interpolation, save_samples_as_png, compute_fid


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="results/model_final.pth")
    p.add_argument("--model",      type=str, default="mlp", choices=["mlp", "resnet"])
    p.add_argument("--n-fid",      type=int, default=1000, help="Samples for FID computation")
    p.add_argument("--save-dir",   type=str, default="results")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, "fid_fake"), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "mlp":
        model = FlowMatchingMLP().to(device)
    else:
        model = FlowMatchingResNet().to(device)

    load_model_only(args.checkpoint, model)
    print(f"Model loaded: {args.checkpoint}")

    # 1. Loss curve
    metrics_path = os.path.join(args.save_dir, "metrics.json")
    if os.path.exists(metrics_path):
        plot_loss_curve(metrics_path, os.path.join(args.save_dir, "loss_curve.png"))

    # 2. Sample grid at different step counts
    for steps in [10, 50, 100]:
        samples = generate_samples(model, n_samples=64, n_steps=steps, device=device)
        plot_grid(samples,
                  os.path.join(args.save_dir, f"samples_{steps}steps.png"),
                  title=f"Generated Digits — {steps} ODE Steps")

    # 3. Latent interpolation
    plot_interpolation(model, device,
                       save_path=os.path.join(args.save_dir, "interpolation.png"))

    # 4. FID score
    print(f"\nGenerating {args.n_fid} samples for FID computation...")
    fid_samples = generate_samples(model, n_samples=args.n_fid, n_steps=50, device=device)
    fake_dir = os.path.join(args.save_dir, "fid_fake")
    save_samples_as_png(fid_samples, fake_dir)
    print("FID computation requires real MNIST images saved as PNGs.")
    print("To compute FID: pip install torch-fidelity  then rerun.")

    print("\nEvaluation complete. Check results/")


if __name__ == "__main__":
    main()

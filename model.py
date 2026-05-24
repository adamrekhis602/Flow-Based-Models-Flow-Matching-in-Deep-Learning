"""
Flow Matching Model Architectures
- FlowMatchingMLP: Simple MLP baseline for MNIST
- SinusoidalEmbedding: Time embedding (like Transformers)
- UNet: Upgraded architecture for better quality
"""

import torch
import torch.nn as nn
import math


class SinusoidalEmbedding(nn.Module):
    """Sinusoidal time embedding — encodes t ∈ [0,1] into a rich feature vector."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) or (B, 1)
        t = t.squeeze(-1)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None] * freqs[None]          # (B, half)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)
        return emb


class FlowMatchingMLP(nn.Module):
    """
    Simple MLP Flow Matching network for MNIST (28x28 = 784-dim).

    Architecture:
        [x_t (784) | t_emb (128)] → Linear(912→512) → SiLU → ... → Linear(512→784)

    Usage:
        model = FlowMatchingMLP()
        v = model(x_t, t)   # predicts velocity field
    """
    def __init__(
        self,
        data_dim: int = 784,
        time_emb_dim: int = 128,
        hidden_dims: list = [512, 512, 512, 512],
    ):
        super().__init__()
        self.time_emb = SinusoidalEmbedding(time_emb_dim)

        in_dim = data_dim + time_emb_dim
        layers = []
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.SiLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, data_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 784) noisy interpolated sample at time t
            t: (B, 1) time in [0, 1]
        Returns:
            v: (B, 784) predicted velocity field
        """
        t_emb = self.time_emb(t)          # (B, 128)
        h = torch.cat([x, t_emb], dim=-1)  # (B, 912)
        return self.net(h)


# ---------------------------------------------------------------------------
# Upgraded U-Net for higher quality (optional)
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    """Residual block with time conditioning."""
    def __init__(self, dim: int, time_emb_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1   = nn.Linear(dim, dim)
        self.act   = nn.SiLU()
        self.time_proj = nn.Linear(time_emb_dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2   = nn.Linear(dim, dim)

    def forward(self, x, t_emb):
        h = self.act(self.fc1(self.norm1(x)))
        h = h + self.time_proj(t_emb)
        h = self.fc2(self.norm2(h))
        return x + h


class FlowMatchingResNet(nn.Module):
    """
    ResNet-style Flow Matching for MNIST — better than plain MLP.
    Uses time-conditioned residual blocks.
    """
    def __init__(self, data_dim: int = 784, time_emb_dim: int = 256, depth: int = 6):
        super().__init__()
        self.time_emb = SinusoidalEmbedding(time_emb_dim)
        self.input_proj  = nn.Linear(data_dim, 512)
        self.blocks = nn.ModuleList([ResBlock(512, time_emb_dim) for _ in range(depth)])
        self.output_proj = nn.Linear(512, data_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h, t_emb)
        return self.output_proj(h)

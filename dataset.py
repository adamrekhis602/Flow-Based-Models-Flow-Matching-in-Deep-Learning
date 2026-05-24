"""
Dataset loading and preprocessing for Flow Matching on MNIST / CIFAR-10.

Windows note: lambdas inside transforms.Compose cannot be pickled by the
Windows multiprocessing spawn backend, so we use top-level callable classes
instead, and set num_workers=0 on Windows automatically.
"""

import sys
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ── Picklable flatten transforms (lambdas don't pickle on Windows) ────────────

class FlattenMNIST:
    """Flatten a 1×28×28 tensor to 784."""
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(-1)


class FlattenCIFAR:
    """Flatten a 3×32×32 tensor to 3072."""
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(-1)


# ── Worker count: 0 on Windows to avoid spawn/pickle issues ──────────────────

def _safe_workers(requested: int) -> int:
    """Return 0 on Windows (spawn start method can't pickle local objects)."""
    if sys.platform == "win32":
        return 0
    return requested


# ── Loaders ──────────────────────────────────────────────────────────────────

def get_mnist_loaders(batch_size: int = 256, num_workers: int = 2):
    """
    Load MNIST dataset, normalize to [-1, 1], flatten to 784-dim vectors.

    Returns:
        train_loader, test_loader
    """
    nw = _safe_workers(num_workers)
    pin = torch.cuda.is_available()          # only pin memory when CUDA is present

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),   # [0,1] → [-1,1]
        FlattenMNIST(),                          # 28×28 → 784
    ])

    train_ds = datasets.MNIST("./data", train=True,  download=True, transform=transform)
    test_ds  = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=nw, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=nw, pin_memory=pin
    )
    return train_loader, test_loader


def get_cifar10_loaders(batch_size: int = 128, num_workers: int = 2):
    """
    Load CIFAR-10 dataset, normalize, flatten to 3072-dim vectors.
    Use FlowMatchingMLP(data_dim=3072) with this loader.

    Returns:
        train_loader, test_loader
    """
    nw = _safe_workers(num_workers)
    pin = torch.cuda.is_available()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        FlattenCIFAR(),                          # 3×32×32 → 3072
    ])

    train_ds = datasets.CIFAR10("./data", train=True,  download=True, transform=transform)
    test_ds  = datasets.CIFAR10("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=nw, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=nw, pin_memory=pin
    )
    return train_loader, test_loader

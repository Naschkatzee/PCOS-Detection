"""Shared utilities for model training."""

import random

import numpy as np
import torch
from torch import nn



def set_seed(seed: int) -> None:
    """Set random seeds and enable deterministic PyTorch operations."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Disable cuDNN algorithm benchmarking.
    torch.backends.cudnn.benchmark = False

    # Use deterministic cuDNN algorithms when available.
    torch.backends.cudnn.deterministic = True

    # Raise an error if PyTorch encounters a known
    # nondeterministic operation without a deterministic alternative.
    torch.use_deterministic_algorithms(
    True,
    warn_only=True,
)



def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total, trainable, and frozen model parameters."""
    total = sum(parameter.numel() for parameter in model.parameters())

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }



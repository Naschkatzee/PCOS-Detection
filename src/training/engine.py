'''
python -c "from src.training.engine import run_epoch; print('Shared training engine imported successfully.')"
'''

from __future__ import annotations

from collections.abc import Iterable

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn


def run_epoch(
    model: nn.Module,
    dataloader: Iterable,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """
    Run one training or evaluation epoch.

    If optimizer is provided, the model is trained.
    Otherwise, the model is evaluated.
    """
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []

    for batch in dataloader:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )
        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        if is_training:
            optimizer.zero_grad(
                set_to_none=True
            )

        with torch.set_grad_enabled(is_training):
            with torch.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = loss_function(
                    logits,
                    labels,
                )

            if is_training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        running_loss += (
            loss.item() * images.size(0)
        )

        predictions = logits.argmax(dim=1)

        all_labels.extend(
            labels.detach().cpu().tolist()
        )
        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

    dataset_size = len(all_labels)

    if dataset_size == 0:
        raise RuntimeError(
            "Dataloader produced no samples."
        )

    return {
        "loss": running_loss / dataset_size,
        "accuracy": accuracy_score(
            all_labels,
            all_predictions,
        ),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        ),
    }
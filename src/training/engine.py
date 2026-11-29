"""
Shared training and evaluation loop for classification models

python -c "from src.training.engine import run_epoch; print('Shared training engine imported successfully.')"

one batch smoke test for the training engine:
python -c "import torch; from torch import nn; from src.data.dataloaders import create_dataloaders; from src.models.dinov2 import create_dinov2_classifier; from src.training.engine import run_epoch; train_loader, _, _ = create_dataloaders(batch_size=8, transform_name='dinov2'); model = create_dinov2_classifier().to('cuda'); optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3); loss_fn = nn.CrossEntropyLoss(); scaler = torch.amp.GradScaler('cuda'); metrics = run_epoch(model, train_loader, loss_fn, torch.device('cuda'), optimizer=optimizer, scaler=scaler); print(metrics)"
"""



from __future__ import annotations

from collections.abc import Iterable

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from src.data.constants import LABEL_TO_INDEX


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

        # Keep frozen BatchNorm statistics unchanged
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                if not any(
                    parameter.requires_grad
                    for parameter in module.parameters()
                ):
                    module.eval()
        # Disable training-mode operations in explicitly frozen modules
        for module in getattr(model, "frozen_eval_modules", ()):
            module.eval()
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
        # Macro F1 is calculated across all three classes, even if a class is
        # absent from the evaluation subset. An absent class receives an F1 score
        # of 0.0. This is an intentional evaluation policy applied consistently
        # across all experiments.
        #
        # If all three classes are present in the validation/test set, this does
        # not change the Macro F1 score. Otherwise, the result may differ from
        # the previous implementation. Existing experiment metrics should not
        # be overwritten
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            labels=list(LABEL_TO_INDEX.values()),
            average="macro",
            zero_division=0,
        ),
    }
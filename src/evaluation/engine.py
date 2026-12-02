"""
shared code that performs the actual evaluation, independent of which model we use

ResNet ──┐
DINOv2 ──┼──→ engine.py → same metrics
OpenUS ──┘


python -c "import torch; from src.data.dataloaders import create_dataloaders; from src.models.dinov2 import create_dinov2_classifier; from src.evaluation.engine import evaluate_model; _, val_loader, _ = create_dataloaders(transform_name='dinov2'); model = create_dinov2_classifier().to('cuda'); metrics, predictions = evaluate_model(model, val_loader, torch.device('cuda')); print(metrics); print('Predictions:', len(predictions)); print(predictions[0])"
"""



from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch import nn


def evaluate_model(
    model: nn.Module,
    dataloader: Iterable,
    device: torch.device,
    number_of_classes: int = 3,
) -> tuple[dict[str, float], list[dict]]:
    """
    Evaluate a classifier and collect per-image predictions.

    Returns:
        metrics:
            Accuracy, balanced accuracy, macro F1,
            and macro one-vs-rest ROC-AUC.

        predictions:
            Per-image labels, predictions, confidence,
            and class probabilities.
    """
    model.eval()

    all_labels: list[int] = []
    all_predictions: list[int] = []
    all_probabilities: list[list[float]] = []
    all_paths: list[str] = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            labels = batch["label"].to(
                device,
                non_blocking=True,
            )

            logits = model(images)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predicted_labels = probabilities.argmax(
                dim=1
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predicted_labels.cpu().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().tolist()
            )

            all_paths.extend(
                str(path)
                for path in batch["path"]
            )

    labels_array = np.asarray(all_labels)
    predictions_array = np.asarray(
        all_predictions
    )
    probabilities_array = np.asarray(
        all_probabilities
    )

    metrics = {
        "accuracy": accuracy_score(
            labels_array,
            predictions_array,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            labels_array,
            predictions_array,
        ),
        # Include all classes, even if some are absent from the evaluation set.
        # An absent class receives an F1 score of 0.0.
        # This keeps Macro F1 consistent with the training engine.
        "macro_f1": f1_score(
            labels_array,
            predictions_array,
            labels=list(range(number_of_classes)),
            average="macro",
            zero_division=0,
        ),
    }


    # Macro one-vs-rest ROC-AUC requires all classes to be present.
    try:
        metrics["macro_roc_auc"] = roc_auc_score(
            labels_array,
            probabilities_array,
            labels=list(range(number_of_classes)),
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        metrics["macro_roc_auc"] = float("nan")

    # Calculate per-class ROC-AUC independently.
    for class_index in range(number_of_classes):
        binary_labels = (
            labels_array == class_index
        ).astype(int)

        # ROC-AUC is undefined without positive and negative samples.
        if len(np.unique(binary_labels)) < 2:
            metrics[f"roc_auc_class_{class_index}"] = float("nan")
        else:
            metrics[f"roc_auc_class_{class_index}"] = roc_auc_score(
                binary_labels,
                probabilities_array[:, class_index],
            )


    prediction_rows = []

    for (
        path,
        true_label,
        predicted_label,
        probabilities,
    ) in zip(
        all_paths,
        all_labels,
        all_predictions,
        all_probabilities,
    ):
        row = {
            "path": path,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "confidence": max(probabilities),
        }

        for class_index, probability in enumerate(
            probabilities
        ):
            row[
                f"probability_class_{class_index}"
            ] = probability

        prediction_rows.append(row)

    return metrics, prediction_rows
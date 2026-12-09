"""
Evaluate a trained DINOv2 experiment.

Example:
    python -m src.evaluation.evaluate_dinov2 \
        --experiment-dir "experiments/YOUR_DINOV2_EXPERIMENT"

        =>

run a proper DINOv2 linear-probe experiment for 15 epochs:

python -m src.training.train_dinov2 ^
    --epochs 15 ^
    --experiment-name dinov2_linear_probe_15ep

python -m src.training.train_dinov2 ^
    --epochs 15 ^
    --experiment-name dinov2_lr_5e-4 ^
    --learning-rate 5e-4

python -m src.training.train_dinov2 ^
    --epochs 15 ^
    --experiment-name dinov2_lr_1e-4 ^
    --learning-rate 1e-4


A small learning-rate ablation was performed for the frozen DINOv2-small linear probe using identical data splits and 
training duration. Learning rates of 1e-3, 5e-4, and 1e-4 yielded best validation Macro F1 scores of 0.7303, 0.7290, and 0.6263, 
respectively. Since 1e-3 and 5e-4 performed essentially identically, 1e-3 was retained as the DINOv2 linear-probe configuration.

python -m src.evaluation.evaluate_dinov2 ^
    --experiment-dir "experiments/2026-09-12_15-39-11_dinov2_linear_probe_15ep"


"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.data.dataloaders import create_dataloaders
from src.evaluation.engine import evaluate_model
from src.experiments import Experiment
from src.models.dinov2 import create_dinov2_classifier

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from src.data.constants import INDEX_TO_LABEL

def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object."""
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError(
            f"Expected JSON object in: {path}"
        )

    return payload


def load_model(
    experiment: Experiment,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct DINOv2 and return the model and its checkpoint."""
    if not experiment.checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{experiment.checkpoint_path}"
        )
    freeze_mode = config.get("freeze_mode", "all")

    if freeze_mode not in ("all", "partial", "none"):
        raise ValueError(
            f"Unsupported DINOv2 freeze mode: {freeze_mode!r}. "
            "Expected 'all', 'partial', or 'none'."
        )

    model = create_dinov2_classifier(
        number_of_classes=3,
        dropout=float(
            config.get("dropout", 0.2)
        ),
        freeze_mode=freeze_mode,
        model_name=str(
            config.get(
                "model_name",
                "facebook/dinov2-small",
            )
        ),
    )

    checkpoint = torch.load(
        experiment.checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, checkpoint


def create_predictions_dataframe(
    prediction_rows: list[dict],
) -> pd.DataFrame:
    """Convert generic evaluation output into experiment CSV format."""
    dataframe = pd.DataFrame(
        prediction_rows
    )

    dataframe["true_index"] = dataframe[
        "true_label"
    ]

    dataframe["predicted_index"] = dataframe[
        "predicted_label"
    ]

    dataframe["true_label"] = dataframe[
        "true_index"
    ].map(INDEX_TO_LABEL)

    dataframe["predicted_label"] = dataframe[
        "predicted_index"
    ].map(INDEX_TO_LABEL)

    dataframe["correct"] = (
        dataframe["true_index"]
        == dataframe["predicted_index"]
    )

    dataframe = dataframe.rename(
        columns={
            "probability_class_0":
                "probability_Dominant_Follicle",
            "probability_class_1":
                "probability_Normal",
            "probability_class_2":
                "probability_PCO",
        }
    )

    return dataframe


def evaluate_experiment(
    experiment: Experiment,
    output_experiment: Experiment | None = None,
) -> None:
    """Evaluate the best DINOv2 checkpoint on the test set."""
    if output_experiment is None:
        output_experiment = experiment
    config = load_json(
        experiment.config_path
    )

    if config.get("model") != "dinov2":
        raise ValueError(
            "This evaluator expects a DINOv2 experiment."
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    model, checkpoint = load_model(
        experiment=experiment,
        config=config,
        device=device,
    )

    _, _, test_loader = create_dataloaders(
        dataset_root=Path(
            config["dataset_root"]
        ),
        splits_root=Path(
            config["splits_root"]
        ),
        image_size=int(
            config.get("image_size", 224)
        ),
        batch_size=int(
            config.get("batch_size", 8)
        ),
        num_workers=int(
            config.get("num_workers", 0)
        ),
        transform_name="dinov2",
    )

    metrics, prediction_rows = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        number_of_classes=3,
    )

    predictions = create_predictions_dataframe(
        prediction_rows
    )

    class_indices = sorted(INDEX_TO_LABEL)

    matrix = confusion_matrix(
        predictions["true_index"],
        predictions["predicted_index"],
        labels=class_indices,
    ).tolist()

    output_experiment.save_predictions(
        predictions
    )

    result = {
        "checkpoint_epoch": int(
            checkpoint.get("epoch", -1)
        ),
        "checkpoint_validation_metrics": (
            checkpoint.get(
                "validation_metrics",
                {},
            )
        ),
        "test_metrics": metrics,
        "confusion_matrix": matrix,
    }

    output_experiment.save_metrics(
        result
    )

    plot_confusion_matrix(
    matrix=matrix,
    output_path=output_experiment.confusion_matrix_path,
    )

    output_experiment.log(
        (
            "DINOv2 test evaluation completed. "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"balanced_accuracy="
            f"{metrics['balanced_accuracy']:.4f}, "
            f"macro_f1="
            f"{metrics['macro_f1']:.4f}, "
            f"macro_roc_auc="
            f"{metrics['macro_roc_auc']:.4f}"
        )
    )

    print("\nTest results")
    print(
        f"Accuracy:          "
        f"{metrics['accuracy']:.4f}"
    )
    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"Macro F1:          "
        f"{metrics['macro_f1']:.4f}"
    )
    print(
        f"Macro ROC-AUC:     "
        f"{metrics['macro_roc_auc']:.4f}"
    )

    print(
        "\nPredictions saved to: "
        f"{output_experiment.predictions_path}"
    )
    print(
        "Metrics saved to: "
        f"{output_experiment.metrics_path}"
    )

def plot_confusion_matrix(
    matrix: list[list[int]],
    output_path: Path,
) -> None:
    """Save a labelled confusion matrix."""
    class_names = [
        INDEX_TO_LABEL[index].replace("_", " ")
        for index in sorted(INDEX_TO_LABEL)
    ]

    figure, axis = plt.subplots(
        figsize=(7, 6)
    )

    image = axis.imshow(matrix)

    axis.set_title(
        "DINOv2-small test confusion matrix"
    )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")

    axis.set_xticks(
        range(len(class_names))
    )
    axis.set_yticks(
        range(len(class_names))
    )

    axis.set_xticklabels(
        class_names,
        rotation=30,
        ha="right",
    )
    axis.set_yticklabels(class_names)

    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
            )

    figure.colorbar(image, ax=axis)
    figure.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained DINOv2 experiment."
        )
    )

    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    help="Optional directory for evaluation results.",
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_args()

    experiment = Experiment.load(
        arguments.experiment_dir
    )

    if arguments.output_dir is None:
        output_experiment = experiment
    else:
        arguments.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        output_experiment = Experiment.load(
            arguments.output_dir
        )

    evaluate_experiment(
        experiment,
        output_experiment,
    )


if __name__ == "__main__":
    main()
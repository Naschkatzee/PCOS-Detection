"""
best USFM from epoch 13
        ↓
load saved checkpoint
        ↓
give it the 42 test images
        ↓
collect predictions
        ↓
calculate test metrics
        ↓
save results

python -m src.evaluation.evaluate_usfm ^
    --experiment-dir experiments\2026-09-13_16-41-18_usfm_linear_probe_15ep
"""


from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.data.dataloaders import create_dataloaders
from src.data.constants import INDEX_TO_LABEL
from src.evaluation.engine import evaluate_model
from src.models.usfm import create_usfm_classifier
from src.experiments.experiment import Experiment

import pandas as pd

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained USFM classifier."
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

    args = parser.parse_args()

    experiment_dir = args.experiment_dir
    experiment = Experiment.load(experiment_dir)

    if args.output_dir is None:
        output_experiment = experiment
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_experiment = Experiment.load(args.output_dir)

    # Read the settings that were used during training.
    with open(
        experiment_dir / "config.json",
        "r",
        encoding="utf-8",
    ) as file:
        config = json.load(file)
    if config.get("model") != "usfm":
        raise ValueError(
            "This evaluator expects a USFM experiment. "
            f"Found model: {config.get('model')!r}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")
    print(f"Experiment: {experiment_dir}")

    freeze_mode = config.get("freeze_mode")

    if freeze_mode not in ("all", "none"):
        raise ValueError(
            f"Unsupported USFM freeze mode: {freeze_mode!r}. "
            "Expected 'all' or 'none'."
        )

    model = create_usfm_classifier(
        number_of_classes=3,
        freeze_backbone=(freeze_mode == "all"),
    )

    # Load the best model saved during training.
    checkpoint = torch.load(
        experiment_dir / "best_checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Load the SAME test split used for the other models.
    _, _, test_loader = create_dataloaders(
        dataset_root=Path(config["dataset_root"]),
        splits_root=Path(config["splits_root"]),
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        transform_name="usfm",
    )

    metrics, prediction_rows = evaluate_model(
    model=model,
    dataloader=test_loader,
    device=device,
    number_of_classes=3,
)

    predictions = pd.DataFrame(prediction_rows) 

    predictions["true_index"] = predictions["true_label"]
    predictions["predicted_index"] = predictions["predicted_label"]

    predictions["true_label"] = (
        predictions["true_index"].map(INDEX_TO_LABEL)
    )

    predictions["predicted_label"] = (
        predictions["predicted_index"].map(INDEX_TO_LABEL)
    )

    predictions["correct"] = (
        predictions["true_index"]
        == predictions["predicted_index"]
    )

    predictions = predictions.rename(
        columns={
            "probability_class_0":
                "probability_Dominant_Follicle",
            "probability_class_1":
                "probability_Normal",
            "probability_class_2":
                "probability_PCO",
        }
    )

    output_experiment.save_predictions(predictions)


    print("\nTest results")
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(
        f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}"
    )
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")
    print(
        f"Macro ROC-AUC:     {metrics['macro_roc_auc']:.4f}"
    )

    # --------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------

    true_labels = predictions[
        "true_index"
    ].to_numpy()

    predicted_labels = predictions[
        "predicted_index"
    ].to_numpy()

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=[0, 1, 2],
    )
    # Use the same metrics format as ResNet-50 and DINOv2.
    result = {
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_validation_metrics": checkpoint.get(
            "validation_metrics", {}
        ),
        "test_metrics": metrics,
        "confusion_matrix": matrix.tolist(),
    }

    output_experiment.save_metrics(result)

    class_names = [
        INDEX_TO_LABEL[index]
        for index in range(3)
    ]

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    display.plot(
        cmap="Blues",
        values_format="d",
    )

    plt.title("USFM Confusion Matrix")
    plt.tight_layout()

    figures_dir = output_experiment.figures_dir
    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.savefig(
        figures_dir / "confusion_matrix.png",
        dpi=200,
    )
    plt.close()

    print("\nConfusion matrix:")
    print(matrix)

    print(
        "\nSaved metrics and predictions to:"
        f"\n{experiment_dir}"
    )


if __name__ == "__main__":
    main()
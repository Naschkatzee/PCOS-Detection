"""
1 epoch test:
python -m src.training.train_usfm ^
    --epochs 1 ^
    --experiment-name usfm_linear_probe_test

python -m src.training.train_usfm ^
    --epochs 15 ^
    --experiment-name usfm_linear_probe_15ep

python -m src.training.train_usfm ^
    --epochs 15 ^
    --experiment-name usfm_lr_5e_4 ^
    --learning-rate 5e-4


    python -m src.training.train_usfm ^
    --epochs 15 ^
    --experiment-name usfm_lr_1e_4 ^
    --learning-rate 1e-4
"""


from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW

from src.data.dataloaders import create_dataloaders
from src.experiments import Experiment
from src.models.usfm import create_usfm_classifier
from src.training.engine import run_epoch
from src.training.utils import set_seed, count_parameters

from src.visualisation.plot_training_history import plot_training_history


def train_experiment(
    arguments: argparse.Namespace,
    experiment: Experiment,
) -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Experiment directory: {experiment.root.resolve()}")
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, validation_loader, _ = create_dataloaders(
        dataset_root=arguments.dataset_root,
        splits_root=arguments.splits_root,
        image_size=arguments.image_size,
        batch_size=arguments.batch_size,
        num_workers=arguments.num_workers,
        transform_name="usfm",
    )

    model = create_usfm_classifier(
        number_of_classes=3,
        freeze_mode=arguments.freeze_mode,
    ).to(device)

    parameter_counts = count_parameters(model)

    print(
        f"Trainable parameters: "
        f"{parameter_counts['trainable']:,} / "
        f"{parameter_counts['total']:,}"
    )

    config = {
        "experiment_name": arguments.experiment_name,
        "model": "usfm",
        "pretrained": True,
        "freeze_mode": arguments.freeze_mode,
        "transform_name": "usfm",
        "dataset_root": str(arguments.dataset_root),
        "splits_root": str(arguments.splits_root),
        "epochs": arguments.epochs,
        "batch_size": arguments.batch_size,
        "image_size": arguments.image_size,
        "num_workers": arguments.num_workers,
        "learning_rate": arguments.learning_rate,
        "weight_decay": arguments.weight_decay,
        "seed": arguments.seed,
        "device": str(device),
        "total_parameters": parameter_counts["total"],
        "trainable_parameters": parameter_counts["trainable"],
    }

    experiment.save_config(config)
    experiment.log("USFM training started.")

    criterion = nn.CrossEntropyLoss()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = AdamW(
        trainable_parameters,
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )

    print(
        f"Trainable parameter tensors: "
        f"{len(trainable_parameters)}"
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda",
    )

    history: list[dict[str, Any]] = []
    best_validation_f1 = float("-inf")

    for epoch in range(
        1,
        arguments.epochs + 1,
    ):
        print(
            f"\nEpoch {epoch}/{arguments.epochs}"
        )

        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            loss_function=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
        )

        validation_metrics = run_epoch(
            model=model,
            dataloader=validation_loader,
            loss_function=criterion,
            device=device,
        )

        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
            }
        )

        experiment.save_history(history)

        print(
            "Train — "
            f"loss: {train_metrics['loss']:.4f}, "
            f"accuracy: {train_metrics['accuracy']:.4f}, "
            f"macro F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            "Validation — "
            f"loss: {validation_metrics['loss']:.4f}, "
            f"accuracy: {validation_metrics['accuracy']:.4f}, "
            f"macro F1: {validation_metrics['macro_f1']:.4f}"
        )

        if (
            validation_metrics["macro_f1"]
            > best_validation_f1
        ):
            best_validation_f1 = (
                validation_metrics["macro_f1"]
            )

            experiment.save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_metrics=validation_metrics,
                arguments=vars(arguments),
            )

            print(
                "Saved new best checkpoint with "
                f"validation macro F1 = "
                f"{best_validation_f1:.4f}"
            )

            experiment.log(
                f"Saved best checkpoint at epoch {epoch}; "
                f"validation macro F1={best_validation_f1:.4f}"
            )

    experiment.log(
        (
            "USFM training completed. "
            f"Best validation macro F1: "
            f"{best_validation_f1:.4f}"
        )
    )

    print(
        "\nTraining history saved to: "
        f"{experiment.history_path}"
    )
    print(
        "Best checkpoint saved to: "
        f"{experiment.checkpoint_path}"
    )


def train(
    arguments: argparse.Namespace,
) -> Experiment:
    set_seed(arguments.seed)

    experiment = Experiment.create(
        name=arguments.experiment_name,
        base_dir=arguments.experiments_root,
    )

    try:
        train_experiment(
            arguments=arguments,
            experiment=experiment,
        )
        plot_training_history(experiment)

        experiment.complete()

        return experiment

    except Exception as error:
        experiment.fail(error)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a frozen USFM classifier."
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "dataset/raw/ovarian_ultrasound"
        ),
    )

    parser.add_argument(
        "--splits-root",
        type=Path,
        default=Path("dataset/splits"),
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default="usfm_linear_probe",
    )

    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=Path("experiments"),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
    "--freeze-mode",
    type=str,
    choices=("all", "partial", "none"),
    default="all",
    help=(
        "all: frozen backbone; "
        "partial: fine-tune last two Transformer blocks; "
        "none: fine-tune entire backbone."
    ),
)
    
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
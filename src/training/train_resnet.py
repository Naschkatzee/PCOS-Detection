"""
Run with:

python -m src.training.train_resnet --epochs 2 --experiment-name resnet50_experiment_manager_test

smoke test:
python -m src.training.run_resnet_experiment --epochs 1 --experiment-name resnet_all_test --freeze-mode all
python -m src.training.run_resnet_experiment --epochs 1 --experiment-name resnet_partial_test --freeze-mode partial --learning-rate 1e-4
python -m src.training.run_resnet_experiment --epochs 1 --experiment-name resnet_full_test --freeze-mode none --learning-rate 1e-5

python -m src.training.run_resnet_experiment --epochs 15 --experiment-name resnet_frozen_15ep --freeze-mode all --learning-rate 1e-3
python -m src.training.run_resnet_experiment --epochs 15 --experiment-name resnet_partial_15ep --freeze-mode partial --learning-rate 1e-4
python -m src.training.run_resnet_experiment --epochs 15 --experiment-name resnet_full_15ep --freeze-mode none --learning-rate 1e-5

python -m src.experiments.build_index

Three transfer-learning strategies were implemented for ResNet-50: fixed feature extraction, 
partial fine-tuning of the final residual stage, and full-network fine-tuning. 
All strategies use identical data splits and preprocessing; only the number of trainable backbone parameters and learning rate differ.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW
from tqdm import tqdm

from src.data.dataloaders import create_dataloaders
from src.experiments import Experiment
from src.models.resnet import create_resnet50_classifier

from src.models.resnet import (
    count_parameters,
    create_resnet50_classifier,
)


def set_seed(seed: int) -> None:
    """Configure reproducible random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """Run one training or validation epoch."""
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_targets: list[int] = []
    all_predictions: list[int] = []

    progress = tqdm(
        data_loader,
        desc="Train" if is_training else "Validation",
        leave=False,
    )

    for batch in progress:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )
        targets = batch["label"].to(
            device,
            non_blocking=True,
        )

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        predictions = logits.argmax(dim=1)

        current_batch_size = targets.size(0)

        total_loss += loss.item() * current_batch_size
        total_correct += (predictions == targets).sum().item()
        total_samples += current_batch_size

        all_targets.extend(
            targets.detach().cpu().tolist()
        )
        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    if total_samples == 0:
        raise RuntimeError(
            "The DataLoader produced no samples."
        )

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "macro_f1": f1_score(
            all_targets,
            all_predictions,
            average="macro",
            zero_division=0,
        ),
    }


def train_experiment(
    arguments: argparse.Namespace,
    experiment: Experiment,
) -> None:
    """Run the ResNet-50 training experiment."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(
        f"Experiment directory: "
        f"{experiment.root.resolve()}"
    )
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    model = create_resnet50_classifier(
            number_of_classes=3,
            freeze_mode=arguments.freeze_mode,
            dropout=arguments.dropout,
        ).to(device)

    parameter_counts = count_parameters(model)

    print(
        f"Trainable parameters: "
        f"{parameter_counts['trainable']:,} / "
        f"{parameter_counts['total']:,}"
    )

    config = {
        "experiment_name": arguments.experiment_name,
        "model": "resnet50",
        "pretrained": True,
        "freeze_mode": arguments.freeze_mode,
        "dataset_root": str(
            arguments.dataset_root
        ),
        "splits_root": str(
            arguments.splits_root
        ),
        "epochs": arguments.epochs,
        "batch_size": arguments.batch_size,
        "image_size": arguments.image_size,
        "num_workers": arguments.num_workers,
        "learning_rate": arguments.learning_rate,
        "weight_decay": arguments.weight_decay,
        "dropout": arguments.dropout,
        "seed": arguments.seed,
        "device": str(device),
        "total_parameters": parameter_counts["total"],
        "trainable_parameters": parameter_counts["trainable"],
        "frozen_parameters": parameter_counts["frozen"],
    }

    experiment.save_config(config)
    experiment.log("Training started.")

    train_loader, validation_loader, _ = create_dataloaders(
        dataset_root=arguments.dataset_root,
        splits_root=arguments.splits_root,
        image_size=arguments.image_size,
        batch_size=arguments.batch_size,
        num_workers=arguments.num_workers,
    )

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
        "Trainable parameter tensors: "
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
            f"\nEpoch {epoch}/"
            f"{arguments.epochs}"
        )

        train_metrics = run_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
        )

        validation_metrics = run_epoch(
            model=model,
            data_loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        epoch_result = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }

        history.append(epoch_result)
        experiment.save_history(history)

        print(
            "Train — "
            f"loss: {train_metrics['loss']:.4f}, "
            f"accuracy: "
            f"{train_metrics['accuracy']:.4f}, "
            f"macro F1: "
            f"{train_metrics['macro_f1']:.4f}"
        )

        print(
            "Validation — "
            f"loss: "
            f"{validation_metrics['loss']:.4f}, "
            f"accuracy: "
            f"{validation_metrics['accuracy']:.4f}, "
            f"macro F1: "
            f"{validation_metrics['macro_f1']:.4f}"
        )

        experiment.log(
            (
                f"Epoch {epoch}: "
                f"train_loss="
                f"{train_metrics['loss']:.4f}, "
                f"train_accuracy="
                f"{train_metrics['accuracy']:.4f}, "
                f"train_macro_f1="
                f"{train_metrics['macro_f1']:.4f}, "
                f"validation_loss="
                f"{validation_metrics['loss']:.4f}, "
                f"validation_accuracy="
                f"{validation_metrics['accuracy']:.4f}, "
                f"validation_macro_f1="
                f"{validation_metrics['macro_f1']:.4f}"
            )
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
                "validation macro F1 = "
                f"{best_validation_f1:.4f}"
            )

            experiment.log(
                (
                    "Saved best checkpoint at "
                    f"epoch {epoch}; "
                    "validation macro F1="
                    f"{best_validation_f1:.4f}"
                )
            )

    experiment.log(
        (
            "Training completed. "
            "Best validation macro F1: "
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
    print(
        "Experiment saved to: "
        f"{experiment.root.resolve()}"
    )


def train(
    arguments: argparse.Namespace,
) -> Experiment:
    """Create and execute one managed experiment."""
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
        experiment.complete()
        return experiment

    except Exception as error:
        experiment.fail(error)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the frozen ResNet-50 baseline."
        )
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
        default="resnet50_frozen_baseline",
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
        "--weight-decay",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--freeze-mode",
        choices=["all", "partial", "none"],
        default="all",
        help=(
            "Which parts of ResNet-50 to fine-tune: "
            "'all' = only classifier head, "
            "'partial' = layer4 + classifier, "
            "'none' = full fine-tuning."
        ),
    )


    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
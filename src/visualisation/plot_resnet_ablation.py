"""
Plot the ResNet-50 fine-tuning ablation study.

Example:
    python -m src.visualisation.plot_resnet_ablation

    =>reports/comparisons/resnet_finetuning_ablation.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_experiment_index(path: Path) -> pd.DataFrame:
    """Load the experiment index."""
    if not path.exists():
        raise FileNotFoundError(
            f"Experiment index not found: {path}"
        )

    return pd.read_csv(path)


def select_ablation_experiments(
    experiments: pd.DataFrame,
) -> pd.DataFrame:
    """Select the three final 15-epoch ResNet ablation runs."""
    selected_names = [
        "resnet_frozen_15ep",
        "resnet_partial_15ep",
        "resnet_full_15ep",
    ]

    selected = experiments[
        experiments["experiment"].apply(
            lambda value: any(
                name in str(value)
                for name in selected_names
            )
        )
    ].copy()

    if len(selected) != 3:
        raise RuntimeError(
            "Expected exactly three ResNet ablation experiments, "
            f"but found {len(selected)}."
        )

    return selected


def prepare_plot_data(
    experiments: pd.DataFrame,
) -> pd.DataFrame:
    """Create readable labels and sort the ablation conditions."""
    label_mapping = {
        "all": "Frozen backbone",
        "partial": "Partial fine-tuning",
        "none": "Full fine-tuning",
    }

    order_mapping = {
        "all": 0,
        "partial": 1,
        "none": 2,
    }

    experiments["label"] = experiments[
        "freeze_mode"
    ].map(label_mapping)

    experiments["order"] = experiments[
        "freeze_mode"
    ].map(order_mapping)

    experiments = experiments.sort_values(
        "order"
    )

    return experiments


def plot_ablation(
    experiments: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot best validation Macro F1 by fine-tuning strategy."""
    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    bars = axis.bar(
        experiments["label"],
        experiments["validation_macro_f1"],
    )

    axis.set_ylabel("Best validation Macro F1")
    axis.set_xlabel("Transfer-learning strategy")
    axis.set_title(
        "ResNet-50 fine-tuning ablation"
    )

    axis.set_ylim(
        0.0,
        max(
            experiments["validation_macro_f1"]
        ) + 0.1,
    )

    axis.grid(
        axis="y",
        alpha=0.3,
    )

    for bar, value in zip(
        bars,
        experiments["validation_macro_f1"],
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )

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

    print(f"Saved: {output_path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize the ResNet-50 fine-tuning ablation."
        )
    )

    parser.add_argument(
        "--index",
        type=Path,
        default=Path(
            "reports/comparisons/experiment_index.csv"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/comparisons/"
            "resnet_finetuning_ablation.png"
        ),
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_args()

    experiments = load_experiment_index(
        arguments.index
    )

    experiments = select_ablation_experiments(
        experiments
    )

    experiments = prepare_plot_data(
        experiments
    )

    print(
        experiments[
            [
                "label",
                "checkpoint_epoch",
                "validation_macro_f1",
                "trainable_parameters",
            ]
        ].to_string(index=False)
    )

    plot_ablation(
        experiments=experiments,
        output_path=arguments.output,
    )


if __name__ == "__main__":
    main()
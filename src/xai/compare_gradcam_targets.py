"""Compare three class-targeted Grad-CAM maps on the SAME ultrasound image.

Run from the project root (Windows CMD):
  python -m src.xai.compare_gradcam_targets --model dinov2 --experiment-dir "experiments/YOUR_DINOV2_RUN"
  python -m src.xai.compare_gradcam_targets --model usfm --experiment-dir "experiments/YOUR_USFM_RUN"

Uses the model, preprocessing, target layer, and patch-token reshape from
src.xai.gradcam_transformers. No changes to training or checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data.constants import INDEX_TO_LABEL
from src.experiments import Experiment
from src.xai.gradcam_resnet import load_json, load_predictions
from src.xai.gradcam_transformers import (
    load_input,
    load_trained_model,
    reshape_vit_tokens,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Grad-CAM targets for one ultrasound")
    parser.add_argument("--model", choices=("dinov2", "usfm"), required=True)
    parser.add_argument("--experiment-dir", required=True, type=Path)
    parser.add_argument(
        "--row-index", type=int, default=0,
        help="Zero-based row in predictions.csv (default: first row)",
    )
    args = parser.parse_args()

    experiment = Experiment.load(args.experiment_dir)
    config = load_json(experiment.config_path)
    predictions = load_predictions(experiment.predictions_path)
    if not 0 <= args.row_index < len(predictions):
        parser.error(f"--row-index must be between 0 and {len(predictions) - 1}")

    row = predictions.iloc[args.row_index]
    relative_path = Path(str(row["path"]))
    dataset_root = Path(config["dataset_root"])
    image_path = relative_path if relative_path.is_absolute() else dataset_root / relative_path
    image_size = int(config.get("image_size", 224))
    display, input_tensor = load_input(image_path, image_size, args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} for {args.model}")
    print(f"Image: {image_path}")
    model, target_layers = load_trained_model(args.model, experiment, config, device)
    model.eval()

    with torch.no_grad():
        probabilities = torch.softmax(model(input_tensor.to(device)), dim=1)[0].cpu().numpy()
    predicted_index = int(np.argmax(probabilities))
    saved_index = int(row["predicted_index"])
    if predicted_index != saved_index:
        print(
            f"WARNING: current prediction {predicted_index} differs from "
            f"saved prediction {saved_index}; check checkpoint/preprocessing."
        )

    # One input and one model; only the class target changes.
    maps: dict[int, np.ndarray] = {}
    with GradCAM(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_vit_tokens,
    ) as cam:
        for class_index in sorted(INDEX_TO_LABEL):
            x = input_tensor.to(device).clone().detach().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            heatmap = cam(
                input_tensor=x,
                targets=[ClassifierOutputTarget(class_index)],
            )[0]
            maps[class_index] = np.asarray(heatmap, dtype=np.float32).copy()
            print(
                f"Target: {INDEX_TO_LABEL[class_index]:19s} "
                f"P={probabilities[class_index]:.3f}, "
                f"CAM range={heatmap.min():.4f}..{heatmap.max():.4f}, "
                f"mean={heatmap.mean():.4f}"
            )

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    axes[0].imshow(display)
    axes[0].set_title("Same input ultrasound")
    axes[0].axis("off")

    for ax, class_index in zip(axes[1:], sorted(INDEX_TO_LABEL)):
        overlay = show_cam_on_image(
            display, maps[class_index], use_rgb=True, image_weight=0.70
        )
        ax.imshow(overlay)
        ax.set_title(
            f"Target: {INDEX_TO_LABEL[class_index].replace('_', ' ')}\n"
            f"P = {probabilities[class_index]:.1%}"
        )
        ax.axis("off")

    fig.suptitle(
        f"{args.model.upper()} | True: {row['true_label']} | "
        f"Predicted: {INDEX_TO_LABEL[predicted_index]} | same image, 3 targets",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    output_dir = experiment.xai_dir / f"gradcam_{args.model}" / "target_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"row_{args.row_index:03d}_all_class_targets.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    class_ids = sorted(INDEX_TO_LABEL)
    print("\nPairwise mean absolute differences between CAM maps:")
    for i, first in enumerate(class_ids):
        for second in class_ids[i + 1:]:
            difference = float(np.mean(np.abs(maps[first] - maps[second])))
            print(
                f"  {INDEX_TO_LABEL[first]} vs {INDEX_TO_LABEL[second]}: "
                f"{difference:.6f}"
            )
    print("Comparison saved:", output_path.resolve())
    print("Note: different CAMs show class dependence, not medical correctness.")


if __name__ == "__main__":
    main()

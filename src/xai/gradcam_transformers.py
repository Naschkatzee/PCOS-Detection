"""Generate Grad-CAM explanations for trained DINOv2 or USFM classifiers.

Examples (Windows CMD):
    python -m src.xai.gradcam_transformers --model dinov2 --experiment-dir "experiments/YOUR_DINOV2_RUN" --include-errors
    python -m src.xai.gradcam_transformers --model usfm --experiment-dir "experiments/YOUR_USFM_RUN" --include-errors

Run from the project root. Requires grad-cam (pytorch-grad-cam), PyTorch,
existing experiment checkpoints and prediction CSVs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.data.constants import IMAGENET_MEAN, IMAGENET_STD, INDEX_TO_LABEL
from src.data.dinov2_transforms import create_dinov2_evaluation_transforms
from src.data.usfm_transforms import create_usfm_evaluation_transforms
from src.experiments import Experiment
from src.models.dinov2 import create_dinov2_classifier
from src.models.usfm import create_usfm_classifier
from src.xai.gradcam_resnet import (
    load_json,
    load_predictions,
    save_explanation,
    select_examples,
)


def reshape_vit_tokens(tensor: torch.Tensor) -> torch.Tensor:
    """Convert [batch, CLS+patch tokens, channels] into [batch, channels, H, W]."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D token activations, got {tuple(tensor.shape)}")
    patch_tokens = tensor[:, 1:, :]
    patch_count = patch_tokens.shape[1]
    grid_size = int(patch_count ** 0.5)
    if grid_size * grid_size != patch_count:
        raise ValueError(f"Expected square patch grid, got {patch_count} patches")
    return patch_tokens.reshape(
        tensor.shape[0], grid_size, grid_size, tensor.shape[2]
    ).permute(0, 3, 1, 2).contiguous()


def load_trained_model(kind: str, experiment: Experiment, config: dict, device: torch.device):
    """Restore the classification model and select a suitable Transformer layer."""
    if config.get("model") != ("dinov2" if kind == "dinov2" else "usfm"):
        raise ValueError(
            f"Expected a {kind} experiment, got config model={config.get('model')!r}"
        )

    if kind == "dinov2":
        freeze_mode = config.get("freeze_mode", "all")
        if freeze_mode not in ("all", "none"):
            raise ValueError(f"Unsupported DINOv2 freeze_mode: {freeze_mode!r}")
        model = create_dinov2_classifier(
            number_of_classes=len(INDEX_TO_LABEL),
            dropout=float(config.get("dropout", 0.2)),
            freeze_backbone=(freeze_mode == "all"),
            model_name=str(config.get("model_name", "facebook/dinov2-small")),
        )
        # For a CLS-token classifier, patch-token gradients in the final
        # token-mixing block can be zero. Use the preceding encoder block.
        target_layers = [model.backbone.encoder.layer[-2].norm1]
    else:
        freeze_mode = config.get("freeze_mode", "all")
        if freeze_mode not in ("all", "none"):
            raise ValueError(f"Unsupported USFM freeze_mode: {freeze_mode!r}")
        model = create_usfm_classifier(
            number_of_classes=len(INDEX_TO_LABEL),
            freeze_backbone=(freeze_mode == "all"),
        )
        # USFM uses mean pooling over patch tokens, so the final block
        # still influences the classifier through its patch representations.
        target_layers = [model.blocks[-1].norm1]

    checkpoint = torch.load(
        experiment.checkpoint_path, map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, target_layers


def load_input(path: Path, image_size: int, kind: str) -> tuple[np.ndarray, torch.Tensor]:
    """Return the model input and its exactly aligned, unnormalized RGB view."""
    if not path.is_file():
        raise FileNotFoundError(f"Ultrasound image not found: {path}")
    transform = (
        create_dinov2_evaluation_transforms(image_size)
        if kind == "dinov2"
        else create_usfm_evaluation_transforms(image_size)
    )
    with Image.open(path) as image:
        image_tensor = transform(image.convert("RGB"))

    mean = torch.tensor(IMAGENET_MEAN, dtype=image_tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=image_tensor.dtype).view(3, 1, 1)
    display = (image_tensor * std + mean).clamp(0, 1)
    display = display.permute(1, 2, 0).numpy().astype(np.float32)
    return display, image_tensor.unsqueeze(0)


def explain_one(model, target_layers, input_tensor, display, target_index, device):
    """Compute class-targeted Grad-CAM and report current predicted class."""
    x = input_tensor.to(device).requires_grad_(True)
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        probabilities = model(x).softmax(dim=1)
        predicted_index = int(probabilities.argmax(dim=1).item())
        confidence = float(probabilities[0, predicted_index].item())

    # Grad-CAM must compute gradients: do NOT wrap this call in no_grad().
    with GradCAM(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_vit_tokens,
    ) as cam:
        heatmap = cam(
            input_tensor=x,
            targets=[ClassifierOutputTarget(target_index)],
        )[0]

    overlay = show_cam_on_image(
        display, heatmap, use_rgb=True, image_weight=0.70
    )
    return overlay, confidence, predicted_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM for DINOv2 and USFM")
    parser.add_argument("--model", choices=("dinov2", "usfm"), required=True)
    parser.add_argument("--experiment-dir", required=True, type=Path)
    parser.add_argument("--examples-per-class", type=int, default=1)
    parser.add_argument("--include-errors", action="store_true")
    parser.add_argument("--target-mode", choices=("predicted", "true"), default="predicted")
    args = parser.parse_args()

    if args.examples_per_class < 1:
        parser.error("--examples-per-class must be at least 1")

    experiment = Experiment.load(args.experiment_dir)
    config = load_json(experiment.config_path)
    predictions = load_predictions(experiment.predictions_path)
    selected = select_examples(
        predictions, args.examples_per_class, args.include_errors
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} for {args.model} Grad-CAM")
    model, target_layers = load_trained_model(args.model, experiment, config, device)

    image_size = int(config.get("image_size", 224))
    image_root = Path(config["dataset_root"])
    output_dir = experiment.xai_dir / f"gradcam_{args.model}"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for number, (_, row) in enumerate(selected.iterrows(), start=1):
        relative_path = Path(str(row["path"]))
        image_path = relative_path if relative_path.is_absolute() else image_root / relative_path
        display, input_tensor = load_input(image_path, image_size, args.model)
        target_index = int(row[
            "predicted_index" if args.target_mode == "predicted" else "true_index"
        ])
        overlay, recomputed_confidence, recomputed_index = explain_one(
            model, target_layers, input_tensor, display, target_index, device
        )
        original_index = int(row["predicted_index"])
        if recomputed_index != original_index:
            print(
                f"WARNING: {relative_path}: saved prediction={original_index}, "
                f"current prediction={recomputed_index}. Check preprocessing/checkpoint."
            )
        correctness = "correct" if bool(row["correct"]) else "incorrect"
        name = (
            f"{number:02d}_{correctness}_true_{row['true_label']}_"
            f"pred_{row['predicted_label']}.png"
        )
        output_path = output_dir / name
        save_explanation(
            original_image=display,
            overlay=overlay,
            row=row,
            target_label=INDEX_TO_LABEL[target_index],
            experiment_name=experiment.root.name,
            output_path=output_path,
        )
        manifest.append({
            "source_path": str(relative_path),
            "true_label": str(row["true_label"]),
            "predicted_label": str(row["predicted_label"]),
            "saved_confidence": float(row["confidence"]),
            "recomputed_confidence": recomputed_confidence,
            "recomputed_predicted_index": recomputed_index,
            "target_mode": args.target_mode,
            "gradcam_target_label": INDEX_TO_LABEL[target_index],
            "output_path": str(output_path),
        })
        print(f"Saved: {output_path}")

    pd.DataFrame(manifest).to_csv(output_dir / "manifest.csv", index=False)
    experiment.log(f"Generated {args.model} Grad-CAM for {len(manifest)} test images")
    print(f"Finished: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

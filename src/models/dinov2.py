"""
DINOv2 classifier for ovarian ultrasound classification.

We're starting with DINOv2-small (dataset is tiny and I'm working with an RTX 3050 Laptop GPU), 
which has 87M parameters and a 384-dimensional embedding space.
The DINOv2-small model is pretrained on ImageNet-22k and fine-tuned

The forward pass takes DINOv2's [CLS] token representation and sends its embedding through our new three-class head:

224 × 224 ultrasound
        ↓
patch embedding
        ↓
DINOv2 Transformer
        ↓
[CLS] representation
        ↓
Dropout
        ↓
Linear layer
        ↓
3 logits
        ↓
Dominant Follicle / Normal / PCO

Smoke test:
python -c "import torch; from src.models.dinov2 import create_dinov2_classifier, count_parameters; model = create_dinov2_classifier(); x = torch.randn(2, 3, 224, 224); y = model(x); print('Output:', y.shape); print('Parameters:', count_parameters(model))"

This experiment is a linear-probe/frozen-feature baseline for DINOv2. The pretrained DINOv2 representation remains fixed and only 
a newly initialized classification head is optimized on the ovarian ultrasound training set. 
This gives us a conceptually close comparison to the frozen ResNet-50 baseline while testing whether DINOv2's 
self-supervised visual representation transfers better to ovarian ultrasound classification.

it resizes the shorter edge to 256, center-crops to 224×224, converts to RGB, rescales to [0,1], and normalizes with ImageNet mean and std.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


DEFAULT_DINOV2_MODEL = "facebook/dinov2-small"


class DINOv2Classifier(nn.Module):
    """DINOv2 backbone with a three-class classification head."""

    def __init__(
        self,
        number_of_classes: int = 3,
        model_name: str = DEFAULT_DINOV2_MODEL,
        dropout: float = 0.2,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()

        if number_of_classes < 2:
            raise ValueError(
                "number_of_classes must be at least 2."
            )

        self.backbone = AutoModel.from_pretrained(
            model_name
        )

        hidden_size = self.backbone.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(
                hidden_size,
                number_of_classes,
            ),
        )

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def forward(
        self,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.backbone(
            pixel_values=pixel_values
        )

        cls_embedding = (
            outputs.last_hidden_state[:, 0, :]
        )

        logits = self.classifier(
            cls_embedding
        )

        return logits


def create_dinov2_classifier(
    number_of_classes: int = 3,
    dropout: float = 0.2,
    freeze_backbone: bool = True,
    model_name: str = DEFAULT_DINOV2_MODEL,
) -> DINOv2Classifier:
    """Create a pretrained DINOv2 classifier."""
    return DINOv2Classifier(
        number_of_classes=number_of_classes,
        model_name=model_name,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
    )


def count_parameters(
    model: nn.Module,
) -> dict[str, int]:
    """Count total, trainable, and frozen parameters."""
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }
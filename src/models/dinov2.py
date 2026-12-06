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
python -c "import torch; from src.models.dinov2 import create_dinov2_classifier; from src.training.utils importcount_parameters; model = create_dinov2_classifier(); x = torch.randn(2, 3, 224, 224); y = model(x); print('Output:', y.shape); print('Parameters:', count_parameters(model))"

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
        freeze_mode: str | None = None,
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

        
        if freeze_mode is None:
            freeze_mode = "all" if freeze_backbone else "none"

        if freeze_mode not in ("all", "partial", "none"):
            raise ValueError(
                "freeze_mode must be 'all', 'partial', or 'none'."
            )

        self.freeze_mode = freeze_mode
        self.freeze_backbone = freeze_mode == "all"

        if freeze_mode in ("all", "partial"):
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

        if freeze_mode == "partial":
            # Fine-tune the last two Transformer blocks.
            for block in self.backbone.encoder.layer[-2:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True


    def train(self, mode: bool = True):
        super().train(mode)

        if self.freeze_mode == "all":
            self.backbone.eval()

        elif self.freeze_mode == "partial":
            # Keep frozen backbone components in eval mode.
            self.backbone.eval()

            # Enable training mode for the last two blocks.
            for block in self.backbone.encoder.layer[-2:]:
                block.train(mode)

        return self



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
    freeze_mode: str | None = None,
) -> DINOv2Classifier:
    """Create a pretrained DINOv2 classifier."""
    return DINOv2Classifier(
        number_of_classes=number_of_classes,
        model_name=model_name,
        dropout=dropout,
        freeze_backbone=freeze_backbone,
        freeze_mode=freeze_mode,
    )

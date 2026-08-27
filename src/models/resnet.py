'''
defines the non-foundation baseline model
It loads ImageNet-pretrained ResNet-50 weights and replaces the original 1000-class classification 
layer with a 3-class head. 
TorchVision’s current API uses ResNet50_Weights.DEFAULT for the recommended pretrained weights (?)
The frozen-backbone mode corresponds to using the pretrained network as a fixed feature extractor


python -c "import torch; from src.models.resnet import create_resnet50_classifier, count_parameters; model = create_resnet50_classifier(); x = torch.randn(2, 3, 224, 224); output = model(x); print(output.shape); print(count_parameters(model))"

to test the 3 freeze modes, run the following command in the terminal:
python -c "from src.models.resnet import create_resnet50_classifier, count_parameters; [print(mode, count_parameters(create_resnet50_classifier(freeze_mode=mode))) for mode in ['all','partial','none']]"

the frozen condition tests transfer learning as a fixed ImageNet feature extractor; 
partial fine-tuning adapts only the highest-level semantic convolutional block (layer4) to ovarian ultrasound; 
full fine-tuning allows the complete representation to adapt but introduces the greatest overfitting risk because the dataset is small.
'''


from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50


FREEZE_MODES = {
    "all",
    "partial",
    "none",
}


def create_resnet50_classifier(
    number_of_classes: int = 3,
    freeze_mode: str = "all",
    dropout: float = 0.2,
) -> nn.Module:
    """
    Create an ImageNet-pretrained ResNet-50 classifier.

    freeze_mode:
        "all"
            Freeze the complete ResNet backbone and train only
            the classification head.

        "partial"
            Freeze the backbone except for layer4. Train layer4
            and the classification head.

        "none"
            Fine-tune the complete network.
    """
    if number_of_classes < 2:
        raise ValueError(
            "number_of_classes must be at least 2."
        )

    if freeze_mode not in FREEZE_MODES:
        raise ValueError(
            f"freeze_mode must be one of {sorted(FREEZE_MODES)}, "
            f"got: {freeze_mode}"
        )

    if not 0.0 <= dropout < 1.0:
        raise ValueError(
            "dropout must be in the range [0, 1)."
        )

    model = resnet50(
        weights=ResNet50_Weights.DEFAULT
    )

    input_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(
            input_features,
            number_of_classes,
        ),
    )

    if freeze_mode == "all":
        for parameter in model.parameters():
            parameter.requires_grad = False

        for parameter in model.fc.parameters():
            parameter.requires_grad = True

    elif freeze_mode == "partial":
        for parameter in model.parameters():
            parameter.requires_grad = False

        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

        for parameter in model.fc.parameters():
            parameter.requires_grad = True

    elif freeze_mode == "none":
        for parameter in model.parameters():
            parameter.requires_grad = True

    return model


def count_parameters(
    model: nn.Module,
) -> dict[str, int]:
    """Count total, trainable, and frozen parameters."""
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total_parameters,
        "trainable": trainable_parameters,
        "frozen": (
            total_parameters
            - trainable_parameters
        ),
    }
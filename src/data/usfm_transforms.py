"""
For preprocessing of ultrasound images for USFM classification.
"""

from __future__ import annotations

from torchvision import transforms
from torchvision.transforms import InterpolationMode
from src.data.constants import IMAGENET_MEAN, IMAGENET_STD


def create_usfm_train_transforms(
    image_size: int = 224,
) -> transforms.Compose:
    """
    Training preprocessing for USFM.

    Based on the official USFM classification pipeline.
    """
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def create_usfm_evaluation_transforms(
    image_size: int = 224,
) -> transforms.Compose:
    """
    Validation and test preprocessing for USFM.
    """
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )
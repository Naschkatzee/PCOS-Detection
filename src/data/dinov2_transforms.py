'''

prepares ultrasound images in the exact form DINOv2 expects before they are passed into the model.

For training, it does this:

ultrasound image
→ resize
→ random crop to 224×224
→ optional horizontal flip
→ small random rotation
→ convert to tensor
→ normalize
→ DINOv2

For validation and testing, it removes the random augmentation:

ultrasound image
→ resize
→ center crop to 224×224
→ convert to tensor
→ normalize
→ DINOv2

dataset.py answers, “How do I load one image and its label?”, while dinov2_transforms.py answers, 
“How should that image be prepared specifically for DINOv2?”

To test:
python -c "from src.data.dinov2_transforms import create_dinov2_train_transforms, create_dinov2_evaluation_transforms; print(create_dinov2_train_transforms()); print(); print(create_dinov2_evaluation_transforms())"
'''

from __future__ import annotations
from torchvision import transforms
from src.data.constants import IMAGENET_MEAN, IMAGENET_STD


def create_dinov2_train_transforms(
    image_size: int = 224,
) -> transforms.Compose:
    """
    Training preprocessing for DINOv2.

    Keeps the official DINOv2 normalization while adding
    conservative augmentation for ultrasound images.
    """

    if image_size <= 0 or image_size > 256:
        raise ValueError(
            "image_size must be between 1 and 256 "
            "for the current DINOv2 preprocessing."
            )

    return transforms.Compose(
        [
            transforms.Resize(
                256,
                antialias=True,
            ),
            transforms.RandomCrop(
                image_size,
            ),
            transforms.RandomHorizontalFlip(
                p=0.5,
            ),
            transforms.RandomRotation(
                degrees=5,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def create_dinov2_evaluation_transforms(
    image_size: int = 224,
) -> transforms.Compose:
    """
    Deterministic evaluation preprocessing matching
    the official DINOv2 processor.
    """
    if image_size <= 0 or image_size > 256:
        raise ValueError(
            "image_size must be between 1 and 256 "
            "for the current DINOv2 preprocessing."
        )
    
    return transforms.Compose(
        [
            transforms.Resize(
                256,
                antialias=True,
            ),
            transforms.CenterCrop(
                image_size,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )
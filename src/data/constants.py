"""Shares class labels for ovarian ultrasound classification."""

LABEL_TO_INDEX = {
    "Dominant_Follicle": 0,
    "Normal": 1,
    "PCO": 2,
}

INDEX_TO_LABEL = {v: k for k, v in LABEL_TO_INDEX.items()}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
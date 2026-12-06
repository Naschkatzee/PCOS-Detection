"""
Ultrasound image
       ↓
USFM pretrained backbone
       ↓
768 learned features
       ↓
new Linear layer
       ↓
3 outputs
       ↓
Dominant Follicle / Normal / PCO

Most of the long list inside VisionTransformer(...) is just copying the settings we found in vit.yaml. 
ain't inventing a new USFM architecture here.

Smoke test:
python -c "from src.models.usfm import create_usfm_classifier; m=create_usfm_classifier(); print('Model created successfully')"

USFM can take 2 ultrasound images and return 3 class scores, exactly like ResNet and DINOv2.

Before doing any training, need to preprocess the ultrasound images to match the input size of USFM (224x224) and normalize them 
using the same mean and std used during USFM pretraining. This ensures that the features extracted by the pretrained backbone are 
meaningful for our classification task.

python -m src.training.train_usfm ^
    --epochs 1 ^
    --experiment-name usfm_fc_norm_test
"""




from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn



# Location of the official USFM repository.
USFM_REPOSITORY = Path("external/USFM")

# Location of the pretrained USFM weights.
DEFAULT_USFM_CHECKPOINT = (
    USFM_REPOSITORY
    / "assets"
    / "FMweight"
    / "USFM_latest.pth"
)


def create_usfm_classifier(
    number_of_classes: int = 3,
    checkpoint_path: Path = DEFAULT_USFM_CHECKPOINT,
    freeze_backbone: bool = True,
    freeze_mode: str | None = None,
) -> nn.Module:
    """
    Create USFM with a classification head.

    The pretrained USFM backbone extracts ultrasound features.
    A new classification head predicts our ovarian classes.
    """

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"USFM checkpoint not found: {checkpoint_path}"
        )

    # Allow Python to import the official USFM implementation.
    repository_path = str(USFM_REPOSITORY.resolve())

    if repository_path not in sys.path:
        sys.path.insert(0, repository_path)

    from usdsgen.modules.backbone.vision_transformer import (
        VisionTransformer,
    )

    # These settings come directly from:
    # external/USFM/configs/model/Cls/vit.yaml
    model = VisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=number_of_classes,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        init_values=0.1,
        use_abs_pos_emb=False,
        use_rel_pos_bias=True,
        use_shared_rel_pos_bias=False,
        use_mean_pooling=True,
    )

    # Load the ultrasound-pretrained backbone weights.
    pretrained_weights = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    from usdsgen.utils.modelutils import (
        remap_pretrained_keys_vit,
    )


    class SimpleLogger:
        def info(self, message: str) -> None:
            print(message)


    logger = SimpleLogger()

    pretrained_weights = remap_pretrained_keys_vit(
        model,
        pretrained_weights,
        logger,
    )

    missing_keys, unexpected_keys = model.load_state_dict(
        pretrained_weights,
        strict=False,
    )

    print("USFM pretrained weights loaded.")
    print("Missing keys:", missing_keys)
    print("Unexpected keys:", unexpected_keys)

    
    if freeze_mode is None:
        freeze_mode = "all" if freeze_backbone else "none"

    if freeze_mode not in ("all", "partial", "none"):
        raise ValueError(
            "freeze_mode must be 'all', 'partial', or 'none'."
        )

    if freeze_mode in ("all", "partial"):
        # Freeze the entire model first.
        for parameter in model.parameters():
            parameter.requires_grad = False

        # fc_norm was not loaded from the pretrained checkpoint.
        # It must remain trainable.
        if model.fc_norm is not None:
            for parameter in model.fc_norm.parameters():
                parameter.requires_grad = True

        # Train the classification head.
        for parameter in model.head.parameters():
            parameter.requires_grad = True

    if freeze_mode == "all":
        # All Transformer blocks must remain in eval mode.
        model.frozen_eval_modules = (model.blocks,)

    elif freeze_mode == "partial":
        # Unfreeze the last two Transformer blocks.
        for block in model.blocks[-2:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        # Only the first ten blocks remain frozen.
        model.frozen_eval_modules = tuple(model.blocks[:-2])



    return model
import torch

from fashion_diffusion.paths import (
    CATVTON_DIR as CATVTON_MODEL_DIR,
    DECOVTON_DIR as DECOVTON_MODEL_DIR,
    DECOVTON_UNET_SUBFOLDER,
    SCHEDULER_DIR as SCHEDULER_MODEL_DIR,
    VAE_DIR as VAE_MODEL_DIR,
)

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

# Local DeCo-VTON try-on weights under FASHION_DIFFUSION_MODEL_WEIGHTS_DIR (UNet under DECOVTON_UNET_SUBFOLDER).
# Missing weights are downloaded into that dir on first load (see fashion_diffusion.weights).
# Upstream release: https://huggingface.co/levinna/DeCo-VTON

# Preprocess checkpoints only (not the CatVTON try-on model) for AutoMasker agnostic-mask generation.
# DensePose/: body-part map (torso, arms, legs, hands, …) — where the body surface is.
# SCHP/: human/fashion parsing (clothes, hair, face, accessories, …) — what is worn on top.
#   Two SCHP heads, same architecture, different label taxonomies (combined with bitwise OR for the mask):
#   - ATR (Active Template Regression, ~18 classes): e.g. Belt, Bag; no Coat/Jumpsuits/Socks/Glove.
#   - LIP (Look Into Person, ~20 classes): e.g. Coat, Glove, Socks, Jumpsuits; no Belt/Bag.
# Together they build the cloth-agnostic mask. Cached under MODEL_WEIGHTS_DIR/CatVTON on first load.
# Upstream: https://huggingface.co/zhengchong/CatVTON

# GP-VTON LFGP warping (VITON-HD 512). Upstream: https://github.com/xiezhy6/GP-VTON
# Requires CUDA + cupy. Checkpoint: fashion_diffusion.paths.gpvton_warp_checkpoint()
GPVTON_RESOLUTION = 512
GPVTON_CLOTH_TYPE = "upper"

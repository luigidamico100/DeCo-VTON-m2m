import torch

from fashion_diffusion.paths import (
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

# Fixed try-on / training resolution (VITON-HD-512).
HEIGHT = 512
WIDTH = 384

# Local DeCo-VTON try-on weights under MODEL_WEIGHTS_DIR (UNet under DECOVTON_UNET_SUBFOLDER).
# Missing weights are downloaded into that dir on first load (see fashion_diffusion.weights).
# Upstream release: https://huggingface.co/levinna/DeCo-VTON

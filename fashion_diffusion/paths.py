from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
DATA_DIR = Path(os.environ["FASHION_DIFFUSION_DATA_DIR"])
OUTPUTS_DIR = DATA_DIR / "outputs"
MODEL_WEIGHTS_DIR = Path(os.environ["FASHION_DIFFUSION_MODEL_WEIGHTS_DIR"])

DECOVTON_DIR = MODEL_WEIGHTS_DIR / "DeCo-VTON"
DECOVTON_UNET_SUBFOLDER = "VITON-HD-512/unet"
VAE_DIR = MODEL_WEIGHTS_DIR / "sd-vae-ft-mse"
SCHEDULER_DIR = MODEL_WEIGHTS_DIR / "stable-diffusion-inpainting"
CATVTON_DIR = MODEL_WEIGHTS_DIR / "CatVTON"
GPVTON_WARP_CHECKPOINT = MODEL_WEIGHTS_DIR / "GP-VTON" / "PBAFN_warp_epoch_121.pth"


def gpvton_data_dir() -> Path:
    """Official GP-VTON VITON-HD-512 pack root (ByteDance parse / densepose layout). Requires FASHION_DIFFUSION_GPVTON_DATA_DIR."""
    return Path(os.environ["FASHION_DIFFUSION_GPVTON_DATA_DIR"])


def gpvton_warp_checkpoint() -> Path:
    """LFGP warping weights for VITON-HD 512 under MODEL_WEIGHTS_DIR/GP-VTON."""
    return GPVTON_WARP_CHECKPOINT

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
DATA_DIR = Path(os.environ["DATA_DIR"])
OUTPUTS_DIR = Path(os.environ["OUTPUTS_DIR"])
PROCESSED_DIR = Path(os.environ["PROCESSED_DIR"])
MODEL_WEIGHTS_DIR = Path(os.environ["MODEL_WEIGHTS_DIR"])

DECOVTON_DIR = MODEL_WEIGHTS_DIR / "DeCo-VTON"
DECOVTON_UNET_SUBFOLDER = "VITON-HD-512/unet"
VAE_DIR = MODEL_WEIGHTS_DIR / "sd-vae-ft-mse"
SCHEDULER_DIR = MODEL_WEIGHTS_DIR / "stable-diffusion-inpainting"
CATVTON_DIR = MODEL_WEIGHTS_DIR / "CatVTON"

# Step outputs of the runners/ pipeline (01 -> 02 -> 03 -> 04).
AUTOMASK_WORN_DIR = PROCESSED_DIR / "01_automask_worn"
TEACHER_GT_DIR = PROCESSED_DIR / "02_teacher_g2m_gt"

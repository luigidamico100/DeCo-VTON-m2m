"""Download missing model weights into FASHION_DIFFUSION_MODEL_WEIGHTS_DIR and reuse them afterward."""

from pathlib import Path

from huggingface_hub import snapshot_download

from fashion_diffusion.paths import CATVTON_DIR, DECOVTON_DIR, SCHEDULER_DIR, VAE_DIR

# Upstream HF repos (cached under MODEL_WEIGHTS_DIR).
CATVTON_HF_REPO = "zhengchong/CatVTON"
DECOVTON_HF_REPO = "levinna/DeCo-VTON"
VAE_HF_REPO = "stabilityai/sd-vae-ft-mse"
SCHEDULER_HF_REPO = "stable-diffusion-v1-5/stable-diffusion-inpainting"


def _ensure_hf_snapshot(local_dir: Path, repo_id: str, allow_patterns: list[str], marker: Path) -> Path:
    if marker.is_file():
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir), allow_patterns=allow_patterns)
    if not marker.is_file():
        raise FileNotFoundError(f"Download from {repo_id} finished but expected file is missing: {marker}")
    return local_dir


def ensure_catvton_dir() -> Path:
    """DensePose + SCHP AutoMasker checkpoints under MODEL_WEIGHTS_DIR/CatVTON."""
    return _ensure_hf_snapshot(
        CATVTON_DIR,
        CATVTON_HF_REPO,
        allow_patterns=["DensePose/*", "SCHP/*"],
        marker=CATVTON_DIR / "DensePose" / "densepose_rcnn_R_50_FPN_s1x.yaml",
    )


def ensure_decovton_dir() -> Path:
    """DeCo-VTON VITON-HD-512 UNet under MODEL_WEIGHTS_DIR/DeCo-VTON."""
    return _ensure_hf_snapshot(
        DECOVTON_DIR,
        DECOVTON_HF_REPO,
        allow_patterns=["VITON-HD-512/*"],
        marker=DECOVTON_DIR / "VITON-HD-512" / "unet" / "config.json",
    )


def ensure_vae_dir() -> Path:
    """SD VAE FT-MSE under MODEL_WEIGHTS_DIR/sd-vae-ft-mse."""
    return _ensure_hf_snapshot(
        VAE_DIR,
        VAE_HF_REPO,
        allow_patterns=["*"],
        marker=VAE_DIR / "config.json",
    )


def ensure_scheduler_dir() -> Path:
    """SD inpainting scheduler config under MODEL_WEIGHTS_DIR/stable-diffusion-inpainting."""
    return _ensure_hf_snapshot(
        SCHEDULER_DIR,
        SCHEDULER_HF_REPO,
        allow_patterns=["scheduler/*"],
        marker=SCHEDULER_DIR / "scheduler" / "scheduler_config.json",
    )

from pathlib import Path

import numpy as np
from PIL import Image

# Matches HR-VITON flat `cloth/` studio background (RGB 246).
WORN_CLOTH_BACKGROUND = 246
DIFF_THRESHOLD = 30


def agnostic_mask_from_pair(person_pil: Image.Image, agnostic_pil: Image.Image, height: int, width: int) -> Image.Image:
    person = np.asarray(person_pil.convert("RGB").resize((width, height), Image.LANCZOS), dtype=np.int16)
    agnostic = np.asarray(agnostic_pil.convert("RGB").resize((width, height), Image.LANCZOS), dtype=np.int16)
    diff = np.abs(person - agnostic).sum(axis=-1)
    mask = (diff > DIFF_THRESHOLD).astype(np.uint8) * 255
    return Image.fromarray(mask, mode="L")


def worn_cloth_from_mask(person_pil: Image.Image, mask_pil: Image.Image) -> Image.Image:
    """Isolate person pixels under the mask on a light-gray (HR-VITON cloth BG) background."""
    person = np.asarray(person_pil.convert("RGB"))
    mask_arr = np.asarray(mask_pil.convert("L").resize(person_pil.size, Image.NEAREST))
    background = np.full_like(person, WORN_CLOTH_BACKGROUND)
    out = np.where(mask_arr[..., None] > 127, person, background)
    return Image.fromarray(out.astype(np.uint8))


def mask_and_worn_cloth_from_agnostic(person_path: Path, agnostic_path: Path) -> tuple[Image.Image, Image.Image]:
    """Agnostic mask + worn cloth from HR-VITON person image and agnostic-v3.2 RGB."""
    person_pil = Image.open(person_path).convert("RGB")
    agnostic_pil = Image.open(agnostic_path).convert("RGB")
    width, height = person_pil.size
    mask_pil = agnostic_mask_from_pair(person_pil, agnostic_pil, height, width)
    cloth_pil = worn_cloth_from_mask(person_pil, mask_pil)
    return mask_pil, cloth_pil


def show_worn_cloth(person_path: Path, cloth_pil: Image.Image) -> None:
    import matplotlib.pyplot as plt

    person = Image.open(person_path).convert("RGB")
    cloth = cloth_pil.convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(person)
    axes[0].set_title(f"person {np.asarray(person).shape}")
    axes[0].axis("off")
    axes[1].imshow(cloth)
    axes[1].set_title(f"worn cloth {np.asarray(cloth).shape}")
    axes[1].axis("off")
    _show_figure(fig)


def save_input_output_figure(person_path: Path, output_pil: Image.Image, save_path: Path, output_title: str) -> None:
    """Save a two-panel figure: original person image | step output."""
    import matplotlib.pyplot as plt

    person = Image.open(person_path).convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(person)
    axes[0].set_title("original")
    axes[0].axis("off")
    if output_pil.mode == "L":
        axes[1].imshow(np.asarray(output_pil), cmap="gray", interpolation="nearest")
    else:
        axes[1].imshow(output_pil.convert("RGB"))
    axes[1].set_title(output_title)
    axes[1].axis("off")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _show_figure(fig) -> None:
    import io

    import matplotlib.pyplot as plt
    from IPython.display import Image as IPyImage
    from IPython.display import display

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    display(IPyImage(data=buf.getvalue()))

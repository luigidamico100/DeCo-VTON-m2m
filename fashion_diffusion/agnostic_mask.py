from pathlib import Path

import numpy as np
import torch
from PIL import Image
from thirdparty.cloth_masker import ATR_MAPPING, AutoMasker, LIP_MAPPING, MASK_CLOTH_PARTS, part_mask_of

from fashion_diffusion.weights import ensure_catvton_dir

# DensePose/SCHP adaptive pool: non-divisible sizes not implemented on MPS — skip MPS, use cuda or cpu.
MASK_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_automasker(catvton_dir: Path | str):
    ensure_catvton_dir()
    repo_path = Path(catvton_dir)
    return AutoMasker(
        densepose_ckpt=str(repo_path / "DensePose"),
        schp_ckpt=str(repo_path / "SCHP"),
        device=MASK_DEVICE,
    )


def generate_agnostic_mask(automasker, person_path: Path, mask_type: str) -> Image.Image:
    return automasker(str(person_path), mask_type)["mask"]


def run_mask_pipeline(automasker, person_path: Path, mask_type: str) -> dict:
    return automasker(str(person_path), mask_type)


def predict_densepose(automasker, image_path: Path) -> Image.Image:
    return automasker.process_densepose(str(image_path))


def predict_densepose_iuv(automasker, image_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return automasker.densepose_processor.predict_iuv(str(image_path), resize=1024)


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


def worn_cloth_from_schp(person_path: Path, schp_atr: Image.Image, schp_lip: Image.Image, mask_type: str) -> Image.Image:
    """Isolate the worn garment on a light-gray background from SCHP ATR/LIP label maps."""
    atr = np.asarray(schp_atr)
    lip = np.asarray(schp_lip)
    cloth_parts = MASK_CLOTH_PARTS[mask_type]
    cloth_mask = part_mask_of(cloth_parts, atr, ATR_MAPPING) | part_mask_of(cloth_parts, lip, LIP_MAPPING)
    cloth_on = cloth_mask.astype(bool)
    h, w = cloth_on.shape
    person = np.asarray(Image.open(person_path).convert("RGB").resize((w, h), Image.LANCZOS))
    background = np.full_like(person, WORN_CLOTH_BACKGROUND)
    out = np.where(cloth_on[..., None], person, background)
    return Image.fromarray(out.astype(np.uint8))


def extract_worn_cloth(automasker, person_path: Path, mask_type: str) -> Image.Image:
    """Isolate the worn garment; runs DensePose+SCHP preprocess for this person only."""
    preprocess = automasker.preprocess_image(str(person_path))
    return worn_cloth_from_schp(person_path, preprocess["schp_atr"], preprocess["schp_lip"], mask_type)


def generate_mask_and_worn_cloth(automasker, person_path: Path, mask_type: str) -> tuple[Image.Image, Image.Image]:
    """Agnostic mask + worn cloth from a single DensePose+SCHP preprocess pass."""
    steps = automasker(str(person_path), mask_type)
    cloth = worn_cloth_from_schp(person_path, steps["schp_atr"], steps["schp_lip"], mask_type)
    return steps["mask"], cloth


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


def _uv_false_color(i_map: np.ndarray, u_map: np.ndarray, v_map: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*i_map.shape, 3), dtype=np.uint8)
    mask = i_map > 0
    rgb[mask, 0] = np.clip(u_map[mask] * 255.0, 0, 255).astype(np.uint8)
    rgb[mask, 1] = np.clip(v_map[mask] * 255.0, 0, 255).astype(np.uint8)
    return rgb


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


def _to_display_rgb(image: Image.Image) -> np.ndarray:
    if image.mode == "P":
        return np.asarray(image.convert("RGB"))
    if image.mode == "L":
        return np.asarray(image)
    return np.asarray(image.convert("RGB"))


def show_mask_pipeline(person_path: Path, steps: dict, mask_type: str) -> None:
    import matplotlib.pyplot as plt

    person = Image.open(person_path).convert("RGB")
    densepose = steps["densepose"]
    schp_atr = steps["schp_atr"]
    schp_lip = steps["schp_lip"]
    mask = steps["mask"].convert("L")

    mask_arr = np.asarray(mask)
    overlay = np.asarray(person).copy()
    overlay[mask_arr > 127] = (overlay[mask_arr > 127] * 0.35 + np.array([255, 64, 64]) * 0.65).astype(np.uint8)

    panels = [
        (person, "1. person", None),
        (_to_display_rgb(densepose), "2. DensePose (body parts)", "nipy_spectral" if densepose.mode == "L" else None),
        (_to_display_rgb(schp_atr), "3. SCHP ATR (clothes/parts)", None),
        (_to_display_rgb(schp_lip), "4. SCHP LIP (clothes/parts)", None),
        (mask_arr, f"5. agnostic mask ({mask_type})", "gray"),
        (overlay, "6. mask on person", None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 10))
    for ax, (img, title, cmap) in zip(axes.flat, panels):
        if cmap is None:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap=cmap, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    _show_figure(fig)


def show_person_cloth_densepose(
    person_path: Path,
    cloth_path: Path,
    person_i: np.ndarray,
    person_u: np.ndarray,
    person_v: np.ndarray,
    cloth_i: np.ndarray,
    cloth_u: np.ndarray,
    cloth_v: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    person = np.asarray(Image.open(person_path).convert("RGB"))
    cloth = np.asarray(Image.open(cloth_path).convert("RGB"))
    person_uv = _uv_false_color(person_i, person_u, person_v)
    cloth_uv = _uv_false_color(cloth_i, cloth_u, cloth_v)
    panels = [
        (person, "person", None, None, None, None),
        (cloth, "cloth", None, None, None, None),
        (person_i, "person DensePose I", "nipy_spectral", person_i, person_u, person_v),
        (cloth_i, "cloth DensePose I", "nipy_spectral", cloth_i, cloth_u, cloth_v),
        (person_uv, "person DensePose UV", None, person_i, person_u, person_v),
        (cloth_uv, "cloth DensePose UV", None, cloth_i, cloth_u, cloth_v),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10, 14))
    for ax, (arr, title, cmap, i_map, u_map, v_map) in zip(axes.flat, panels):
        if cmap is None:
            ax.imshow(arr)
        else:
            ax.imshow(arr, cmap=cmap, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")

        def format_coord(x, y, arr=arr, i_map=i_map, u_map=u_map, v_map=v_map):
            xi, yi = int(x + 0.5), int(y + 0.5)
            if yi < 0 or yi >= arr.shape[0] or xi < 0 or xi >= arr.shape[1]:
                return ""
            if i_map is not None:
                return f"x={xi}, y={yi}, I={int(i_map[yi, xi])}, U={u_map[yi, xi]:.3f}, V={v_map[yi, xi]:.3f}"
            pixel = arr[yi, xi]
            r, g, b = (int(v) for v in pixel[:3])
            return f"x={xi}, y={yi}, RGB=({r}, {g}, {b})"

        ax.format_coord = format_coord

    status = fig.text(0.5, 0.01, "move over an image to see pixel values", ha="center", fontsize=11)

    def on_move(event):
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        if not event.inaxes.images:
            return
        status.set_text(event.inaxes.format_coord(event.xdata, event.ydata))
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.show()

import logging
import warnings
from pathlib import Path

import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image, ImageFilter
from decovton import DeCoVTONPipeline

from fashion_diffusion.agnostic_mask import agnostic_mask_from_pair
from fashion_diffusion.config import DEVICE, HEIGHT, WIDTH
from fashion_diffusion.weights import ensure_decovton_dir, ensure_scheduler_dir, ensure_vae_dir

# diffusers still forwards local_dir_use_symlinks; huggingface_hub ignores it and warns.
warnings.filterwarnings("ignore", message=r"The `local_dir_use_symlinks` argument is deprecated and ignored")


class _DropVaeFp32ToWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "should be kept in float32" not in record.getMessage()


# Child logger emits this; parent-logger filters are skipped on propagation.
logging.getLogger("diffusers.models.modeling_utils").addFilter(_DropVaeFp32ToWarning())


def load_pipeline(
    model_dir: Path | str,
    unet_subfolder: str,
    dtype: torch.dtype,
    vae_dir: Path | str,
    scheduler_dir: Path | str,
) -> DeCoVTONPipeline:
    ensure_decovton_dir()
    ensure_vae_dir()
    ensure_scheduler_dir()
    pipe = DeCoVTONPipeline.from_vton_checkpoint(
        hf_repo=str(model_dir),
        subfolder=unet_subfolder,
        torch_dtype=dtype,
        vae_repo=str(vae_dir),
        scheduler_repo=str(scheduler_dir),
    )
    return pipe.to(DEVICE)


def masked_person_from_mask(person: Image.Image, mask_pil: Image.Image, height: int, width: int) -> Image.Image:
    person_arr = np.asarray(person.convert("RGB").resize((width, height), Image.LANCZOS), dtype=np.uint8)
    mask_arr = np.asarray(mask_pil.convert("L").resize((width, height), Image.NEAREST))
    out = person_arr.copy()
    out[mask_arr > 127] = 128
    return Image.fromarray(out, mode="RGB")


def prepare_inputs(person_path: Path, cloth_path: Path, agnostic_path: Path, height: int = HEIGHT, width: int = WIDTH) -> tuple[torch.Tensor, torch.Tensor]:
    person_pil = Image.open(person_path).convert("RGB")
    cloth_pil = Image.open(cloth_path).convert("RGB")
    agnostic_pil = Image.open(agnostic_path).convert("RGB")
    mask_pil = agnostic_mask_from_pair(person_pil, agnostic_pil, height, width)
    return prepare_inputs_from_mask(person_path, cloth_path, mask_pil, height, width)


def _as_rgb_pil(image: Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def prepare_inputs_from_mask(person_path: Path, cloth: Path | Image.Image, mask_pil: Image.Image, height: int = HEIGHT, width: int = WIDTH) -> tuple[torch.Tensor, torch.Tensor]:
    vae_proc = VaeImageProcessor(vae_scale_factor=8)
    mask_proc = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)

    person_pil = Image.open(person_path).convert("RGB")
    cloth_pil = _as_rgb_pil(cloth)
    mask_pil = mask_pil.convert("L")

    person = vae_proc.preprocess(person_pil, height, width)
    cloth_t = vae_proc.preprocess(cloth_pil, height, width)
    mask = mask_proc.preprocess(mask_pil, height, width)

    masked = person * (mask < 0.5)
    condition = torch.cat([masked, cloth_t], dim=2)
    return condition, mask


def run_tryon(
    pipe: DeCoVTONPipeline,
    condition: torch.Tensor,
    mask: torch.Tensor,
    num_inference_steps: int = 50,
    guidance_scale: float = 2.5,
    seed: int = 42,
) -> list[Image.Image]:
    device = pipe.device
    dtype = pipe.unet.dtype
    condition = condition.to(device=device, dtype=dtype)
    mask = mask.to(device=device, dtype=dtype)
    batch_size = condition.shape[0]
    generator = [torch.Generator(device=device).manual_seed(seed) for _ in range(batch_size)]
    results, _ = pipe(
        condition_image=condition,
        mask=mask,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        output_type="pil",
        scheduler_type="ddim",
        eta=1.0,
        concat_mode="latent",
    )
    return results


def repaint(person: Image.Image, mask: Image.Image, result: Image.Image) -> Image.Image:
    """Blend the generated result onto the original person using a soft (blurred) mask."""
    _, h = result.size
    kernel_size = h // 50
    if kernel_size % 2 == 0:
        kernel_size += 1
    person_img = person.convert("RGB").resize(result.size, Image.LANCZOS)
    mask_img = mask.convert("L").resize(result.size, Image.NEAREST).filter(ImageFilter.GaussianBlur(kernel_size))
    person_np = np.asarray(person_img, dtype=np.float32)
    result_np = np.asarray(result.convert("RGB"), dtype=np.float32)
    mask_np = np.asarray(mask_img, dtype=np.float32) / 255.0
    mask_np = mask_np[..., None]
    out = person_np * (1.0 - mask_np) + result_np * mask_np
    return Image.fromarray(out.astype(np.uint8), mode="RGB")


def save_result(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def save_gt_vs_result(gt: Image.Image, result: Image.Image, path: Path) -> Path:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 6))
    axes[0].imshow(gt)
    axes[0].set_title("GT")
    axes[0].axis("off")
    axes[1].imshow(result)
    axes[1].set_title("generated")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_gt_vs_predictions(
    person1: Image.Image,
    person2: Image.Image,
    base_model: Image.Image,
    finetuned_model: Image.Image,
    gt: Image.Image,
    path: Path,
    figure_title: str,
    base_model_title: str,
    finetuned_model_title: str,
) -> Path:
    """Save a 5-panel compare figure: row1 person1|person2, row2 base|finetuned|GT."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(2, 6, figure=fig)
    ax_person1 = fig.add_subplot(gs[0, 0:3])
    ax_person2 = fig.add_subplot(gs[0, 3:6])
    ax_base = fig.add_subplot(gs[1, 0:2])
    ax_finetuned = fig.add_subplot(gs[1, 2:4])
    ax_gt = fig.add_subplot(gs[1, 4:6])
    panels = [
        (ax_person1, person1, "person1"),
        (ax_person2, person2, "person2"),
        (ax_base, base_model, base_model_title),
        (ax_finetuned, finetuned_model, finetuned_model_title),
        (ax_gt, gt, "GT"),
    ]
    for ax, image, title in panels:
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(figure_title)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_m2m_eval_figure(
    person1: Image.Image,
    person1_agnostic: Image.Image,
    person2: Image.Image,
    worn_cloth2: Image.Image,
    prediction: Image.Image,
    gt: Image.Image,
    path: Path,
    figure_title: str,
    prediction_title: str,
    gt_title: str,
) -> Path:
    """Save a 3x2 figure: person1|agnostic, person2|worn cloth 2, prediction|GT."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 2, figsize=(8, 12))
    panels = [
        (axes[0, 0], person1, "person1"),
        (axes[0, 1], person1_agnostic, "person1 agnostic"),
        (axes[1, 0], person2, "person2"),
        (axes[1, 1], worn_cloth2, "worn cloth 2"),
        (axes[2, 0], prediction, prediction_title),
        (axes[2, 1], gt, gt_title),
    ]
    for ax, image, title in panels:
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(figure_title)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_person_cloth_result(
    person: Image.Image,
    cloth: Image.Image,
    agnostic: Image.Image,
    mask: Image.Image,
    result: Image.Image,
    path: Path,
    person_title: str,
    cloth_title: str,
    agnostic_title: str,
    mask_title: str,
    result_title: str,
    figure_title: str,
) -> Path:
    """Save a 2x4 figure: person|cloth / agnostic|mask on the left, large result (2x2) on the right."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 9))
    gs = GridSpec(2, 4, figure=fig)
    ax_person = fig.add_subplot(gs[0, 0])
    ax_cloth = fig.add_subplot(gs[0, 1])
    ax_agnostic = fig.add_subplot(gs[1, 0])
    ax_mask = fig.add_subplot(gs[1, 1])
    ax_result = fig.add_subplot(gs[:, 2:])
    ax_person.imshow(person)
    ax_person.set_title(person_title)
    ax_person.axis("off")
    ax_cloth.imshow(cloth)
    ax_cloth.set_title(cloth_title)
    ax_cloth.axis("off")
    ax_agnostic.imshow(agnostic)
    ax_agnostic.set_title(agnostic_title)
    ax_agnostic.axis("off")
    ax_mask.imshow(mask.convert("L"), cmap="gray")
    ax_mask.set_title(mask_title)
    ax_mask.axis("off")
    ax_result.imshow(result)
    ax_result.set_title(result_title)
    ax_result.axis("off")
    fig.suptitle(figure_title)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _show_figure(fig) -> None:
    import io

    import matplotlib.pyplot as plt
    from IPython.display import Image, display

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue()))


def show_inputs(person_path: Path, cloth_path: Path, agnostic_path: Path) -> None:
    import matplotlib.pyplot as plt

    person = Image.open(person_path)
    cloth = Image.open(cloth_path)
    agnostic = Image.open(agnostic_path)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(person)
    axes[0].set_title(f"person {np.asarray(person).shape}")
    axes[0].axis("off")
    axes[1].imshow(cloth)
    axes[1].set_title(f"cloth {np.asarray(cloth).shape}")
    axes[1].axis("off")
    axes[2].imshow(agnostic)
    axes[2].set_title(f"agnostic {np.asarray(agnostic).shape}")
    axes[2].axis("off")
    _show_figure(fig)


def show_person_mask(person_path: Path, mask_pil: Image.Image) -> None:
    import matplotlib.pyplot as plt

    person = Image.open(person_path)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(person)
    axes[0].set_title(f"person {np.asarray(person).shape}")
    axes[0].axis("off")
    axes[1].imshow(mask_pil.convert("L"), cmap="gray")
    axes[1].set_title(f"mask {np.asarray(mask_pil.convert('L')).shape}")
    axes[1].axis("off")
    _show_figure(fig)


def show_person_cloth_mask(person_path: Path, cloth_path: Path, mask_pil: Image.Image) -> None:
    import matplotlib.pyplot as plt

    person = Image.open(person_path)
    cloth = Image.open(cloth_path)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(person)
    axes[0].set_title(f"person {np.asarray(person).shape}")
    axes[0].axis("off")
    axes[1].imshow(cloth)
    axes[1].set_title(f"cloth {np.asarray(cloth).shape}")
    axes[1].axis("off")
    axes[2].imshow(mask_pil.convert("L"), cmap="gray")
    axes[2].set_title(f"mask {np.asarray(mask_pil.convert('L')).shape}")
    axes[2].axis("off")
    _show_figure(fig)


def show_condition_and_mask(condition: torch.Tensor, mask: torch.Tensor) -> None:
    import matplotlib.pyplot as plt

    condition_img = ((condition[0].permute(1, 2, 0) + 1) / 2).clamp(0, 1).cpu().numpy()
    mask_img = mask[0, 0].cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    axes[0].imshow(condition_img)
    axes[0].set_title(f"condition {tuple(condition.shape)}")
    axes[0].axis("off")
    axes[1].imshow(mask_img, cmap="gray")
    axes[1].set_title(f"mask {tuple(mask.shape)}")
    axes[1].axis("off")
    _show_figure(fig)


def save_result_figure(person: Image.Image, cloth: Image.Image, result: Image.Image, path: Path, result_title: str = "try-on") -> Path:
    """Save a three-panel figure: person | cloth | result (same layout as show_result)."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(person)
    axes[0].set_title("person")
    axes[0].axis("off")
    axes[1].imshow(cloth)
    axes[1].set_title("cloth")
    axes[1].axis("off")
    axes[2].imshow(result)
    axes[2].set_title(result_title)
    axes[2].axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def show_result(person_path: Path, cloth: Path | Image.Image, result: Image.Image) -> None:
    import matplotlib.pyplot as plt

    person = Image.open(person_path).convert("RGB")
    cloth_pil = _as_rgb_pil(cloth)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(person)
    axes[0].set_title("person")
    axes[0].axis("off")
    axes[1].imshow(cloth_pil)
    axes[1].set_title("cloth")
    axes[1].axis("off")
    axes[2].imshow(result)
    axes[2].set_title("try-on")
    axes[2].axis("off")
    _show_figure(fig)

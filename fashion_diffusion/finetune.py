from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.image_processor import VaeImageProcessor
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file, save_file

from fashion_diffusion.config import DEVICE, HEIGHT, WIDTH
from fashion_diffusion.m2m import agnostic_mask_path, load_unpaired_pairs, teacher_gt_path, worn_cloth_path
from fashion_diffusion.paths import DATA_DIR

LORA_FILENAME = "unet_lora.safetensors"
# Cross-attention is disabled by SkipAttnProcessor, so only self-attention (attn1) projections are adapted.
LORA_TARGET_MODULES = ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"]


class M2MTrainDataset(torch.utils.data.Dataset):
    """Unpaired m2m samples: person1 + step-01 mask, person2 worn cloth (step 01) as condition, step-02 s2m teacher image as target.

    Callers choose which HR-VITON splits to include (step 03 trains on train only).
    """

    def __init__(self, n: int, splits: tuple[str, ...] = ("train",)):
        self.samples = []
        for split in splits:
            for person1_name, person2_name in load_unpaired_pairs(split, n):
                person_path = DATA_DIR / split / "image" / person1_name
                cloth_path = worn_cloth_path(split, person2_name)
                mask_path = agnostic_mask_path(split, person1_name)
                target_path = teacher_gt_path(split, person1_name, person2_name)
                for path in (person_path, cloth_path, mask_path, target_path):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                self.samples.append((person_path, cloth_path, mask_path, target_path))
        self.vae_proc = VaeImageProcessor(vae_scale_factor=8)
        self.mask_proc = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        person_path, cloth_path, mask_path, target_path = self.samples[i]
        person = self.vae_proc.preprocess(Image.open(person_path).convert("RGB"), HEIGHT, WIDTH)[0]
        cloth = self.vae_proc.preprocess(Image.open(cloth_path).convert("RGB"), HEIGHT, WIDTH)[0]
        mask = self.mask_proc.preprocess(Image.open(mask_path).convert("L"), HEIGHT, WIDTH)[0]
        target = self.vae_proc.preprocess(Image.open(target_path).convert("RGB"), HEIGHT, WIDTH)[0]
        return {"person": person, "cloth": cloth, "mask": mask, "target": target}


def add_lora(unet, rank: int) -> None:
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGET_MODULES))


def training_loss(unet, vae, scheduler, batch: dict, garment_dropout: float) -> torch.Tensor:
    """Noise-prediction loss mirroring DeCoVTONPipeline's 9-channel input [z_t | mask | cond], stacked person-over-garment along height.

    The masked-person condition comes from batch["person"]; the denoising target is batch["target"] (s2m teacher image).
    Decoupled loss: only the person (top) half is supervised. Garment dropout zeroes the garment half of z_t and cond,
    matching the pipeline's garment-free unconditional branch used for CFG.
    """
    device = unet.device
    person = batch["person"].to(device, dtype=vae.dtype)
    cloth = batch["cloth"].to(device, dtype=vae.dtype)
    mask = batch["mask"].to(device, dtype=vae.dtype)
    target = batch["target"].to(device, dtype=vae.dtype)
    sf = vae.config.scaling_factor
    with torch.no_grad():
        z_gt = vae.encode(target).latent_dist.sample() * sf
        z_p0 = vae.encode(person * (mask < 0.5)).latent_dist.sample() * sf
        z_g0 = vae.encode(cloth).latent_dist.sample() * sf
    batch_size, _, h, _ = z_gt.shape
    mask_top = F.interpolate(mask, size=z_gt.shape[2:], mode="nearest")
    mask_lat = torch.cat([mask_top, torch.zeros_like(mask_top)], dim=2)
    cond = torch.cat([z_p0, z_g0], dim=2)
    z0 = torch.cat([z_gt, z_g0], dim=2)
    eps = torch.randn_like(z0)
    t = torch.randint(0, scheduler.config.num_train_timesteps, (batch_size,), device=device)
    z_t = scheduler.add_noise(z0, eps, t)

    keep_garment = (torch.rand(batch_size, device=device) >= garment_dropout).to(z0.dtype).view(batch_size, 1, 1, 1)
    garment_gate = torch.cat([torch.ones_like(mask_top), keep_garment.expand_as(mask_top)], dim=2)
    z_t = z_t * garment_gate
    cond = cond * garment_gate

    pred = unet(torch.cat([z_t, mask_lat, cond], dim=1), t, encoder_hidden_states=None, return_dict=False)[0]
    return F.mse_loss(pred[:, :, :h].float(), eps[:, :, :h].float())


def mean_loss(unet, vae, scheduler, loader: torch.utils.data.DataLoader) -> float:
    """Mean noise-prediction loss over a loader (no garment dropout)."""
    was_training = unet.training
    unet.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = training_loss(unet, vae, scheduler, batch, garment_dropout=0.0)
            total += loss.item() * batch["person"].shape[0]
            n += batch["person"].shape[0]
    if was_training:
        unet.train()
    return total / n


def save_loss_plot(steps: list[int], batch_losses: list[float], save_path: Path, steps_per_epoch: int, moving_average_window: int = 20) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, batch_losses, label="mean batch", marker="o", linewidth=1.0, alpha=0.7)
    if len(batch_losses) >= moving_average_window:
        ma_steps = []
        ma_vals = []
        for i in range(moving_average_window - 1, len(batch_losses)):
            start = i + 1 - moving_average_window
            ma_steps.append(steps[i])
            ma_vals.append(sum(batch_losses[start : i + 1]) / moving_average_window)
        ax.plot(ma_steps, ma_vals, label=f"moving avg (w={moving_average_window})", linewidth=2.0, color="C1")
    max_step = max(steps)
    for epoch_end in range(steps_per_epoch, max_step + 1, steps_per_epoch):
        ax.axvline(epoch_end, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("m2m LoRA mean batch loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_lora(unet, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dict = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in get_peft_model_state_dict(unet).items()}
    path = out_dir / LORA_FILENAME
    save_file(state_dict, str(path))
    return path


def load_lora(unet, lora_dir: Path, rank: int) -> None:
    add_lora(unet, rank)
    result = set_peft_model_state_dict(unet, load_file(str(lora_dir / LORA_FILENAME)))
    if result.unexpected_keys:
        raise RuntimeError(f"Unexpected LoRA keys when loading {lora_dir}: {result.unexpected_keys[:5]}")

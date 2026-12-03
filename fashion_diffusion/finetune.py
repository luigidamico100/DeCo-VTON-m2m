from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.image_processor import VaeImageProcessor
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file, save_file

from fashion_diffusion.m2m import SPLITS, agnostic_mask_path, load_unpaired_pairs, teacher_gt_path, worn_cloth_path
from fashion_diffusion.paths import DATA_DIR

LORA_FILENAME = "unet_lora.safetensors"
# Cross-attention is disabled by SkipAttnProcessor, so only self-attention (attn1) projections are adapted.
LORA_TARGET_MODULES = ["attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"]


class M2MTrainDataset(torch.utils.data.Dataset):
    """Unpaired m2m samples from train and test: person1 + step-01 mask, person2 worn cloth (step 01) as condition, step-02 g2m teacher image as target."""

    def __init__(self, n: int, height: int, width: int):
        self.samples = []
        for split in SPLITS:
            for person1_name, person2_name in load_unpaired_pairs(split, n):
                person_path = DATA_DIR / split / "image" / person1_name
                cloth_path = worn_cloth_path(split, person2_name)
                mask_path = agnostic_mask_path(split, person1_name)
                target_path = teacher_gt_path(split, person1_name, person2_name)
                for path in (person_path, cloth_path, mask_path, target_path):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                self.samples.append((person_path, cloth_path, mask_path, target_path))
        self.height = height
        self.width = width
        self.vae_proc = VaeImageProcessor(vae_scale_factor=8)
        self.mask_proc = VaeImageProcessor(vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        person_path, cloth_path, mask_path, target_path = self.samples[i]
        person = self.vae_proc.preprocess(Image.open(person_path).convert("RGB"), self.height, self.width)[0]
        cloth = self.vae_proc.preprocess(Image.open(cloth_path).convert("RGB"), self.height, self.width)[0]
        mask = self.mask_proc.preprocess(Image.open(mask_path).convert("L"), self.height, self.width)[0]
        target = self.vae_proc.preprocess(Image.open(target_path).convert("RGB"), self.height, self.width)[0]
        return {"person": person, "cloth": cloth, "mask": mask, "target": target}


def add_lora(unet, rank: int) -> None:
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGET_MODULES))


def training_loss(unet, vae, scheduler, batch: dict, garment_dropout: float) -> torch.Tensor:
    """Noise-prediction loss mirroring DeCoVTONPipeline's 9-channel input [z_t | mask | cond], stacked person-over-garment along height.

    The masked-person condition comes from batch["person"]; the denoising target is batch["target"] (g2m teacher image).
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

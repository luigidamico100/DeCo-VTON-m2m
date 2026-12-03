import argparse
import csv
import json
import time
from datetime import datetime

import torch
from tqdm import tqdm

from fashion_diffusion.config import (
    DECOVTON_MODEL_DIR,
    DECOVTON_UNET_SUBFOLDER,
    DEVICE,
    SCHEDULER_MODEL_DIR,
    VAE_MODEL_DIR,
)
from fashion_diffusion.decovton import load_pipeline
from fashion_diffusion.finetune import LORA_TARGET_MODULES, M2MTrainDataset, add_lora, save_lora, training_loss
from fashion_diffusion.m2m import SPLITS, teacher_config_path
from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR, OUTPUTS_DIR, TEACHER_GT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 03: LoRA finetune of the DeCo-VTON UNet for m2m on train+test. Condition = person1 agnostic + person2 worn cloth; target = g2m teacher image from step 02.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Input (train and test):\n"
            f"  pair list:  {DATA_DIR}/{{split}}_pairs.txt  (person1 person2)\n"
            f"  person1:    {DATA_DIR}/{{split}}/image/<person1>.jpg\n"
            f"  mask:       {AUTOMASK_WORN_DIR}/{{split}}/agnostic/<person1_stem>.png  (step 01)\n"
            f"  worn cloth: {AUTOMASK_WORN_DIR}/{{split}}/worn_cloth/<person2_stem>.png  (step 01)\n"
            f"  teacher GT: {TEACHER_GT_DIR}/{{split}}/<person1_stem>__<person2_stem>.png  (step 02)\n"
            "\n"
            "Output (under OUTPUTS_DIR):\n"
            f"  run:        {OUTPUTS_DIR}/train_m2m_<YYYYMMDD_HHMMSS>/\n"
            "              config.json, loss.csv,\n"
            "              checkpoints/step_XXXXX/{unet_lora.safetensors,config.json},\n"
            "              lora/{unet_lora.safetensors,config.json}  (pass to 04_eval_tryon --lora-dir)"
        ),
    )
    parser.add_argument("--n", type=int, default=-1, help="Number of pairs from each of train and test (first N lines of each {split}_pairs.txt); -1 = all")
    parser.add_argument("--steps", type=int, default=2000, help="Optimizer steps")
    parser.add_argument("--batch-size", type=int, default=1, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate for LoRA params")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (lora_alpha = rank)")
    parser.add_argument("--garment-dropout", type=float, default=0.1, help="Probability of dropping the garment condition per sample (garment-free guidance)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (data order, noise, timesteps, dropout)")
    parser.add_argument("--height", type=int, default=512, help="Training height in pixels")
    parser.add_argument("--width", type=int, default=384, help="Training width in pixels")
    parser.add_argument("--save-every", type=int, default=500, help="Save a LoRA checkpoint every N steps")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=False, help="Enable UNet gradient checkpointing (less memory, slower)")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    torch.manual_seed(args.seed)
    print(f"==== Device: {DEVICE}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUTS_DIR / f"train_m2m_{stamp}"
    run_dir.mkdir(parents=True)
    teacher_config = json.loads(teacher_config_path().read_text())

    config = {
        "protocol": "m2m",
        "splits": list(SPLITS),
        "n": args.n,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "rank": args.rank,
        "lora_target_modules": LORA_TARGET_MODULES,
        "garment_dropout": args.garment_dropout,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "save_every": args.save_every,
        "grad_checkpointing": args.grad_checkpointing,
        "automask_worn_dir": str(AUTOMASK_WORN_DIR),
        "teacher_gt_dir": str(TEACHER_GT_DIR),
        "teacher_config": teacher_config,
        "decovton_model_dir": str(DECOVTON_MODEL_DIR),
        "decovton_unet_subfolder": DECOVTON_UNET_SUBFOLDER,
        "autocast": "bfloat16" if DEVICE == "cuda" else "none",
        "device": DEVICE,
    }
    config_text = json.dumps(config, indent=2) + "\n"
    (run_dir / "config.json").write_text(config_text)
    print(f"==== Run dir: {run_dir}")

    dataset = M2MTrainDataset(args.n, args.height, args.width)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers)
    print(f"==== Train pairs: {len(dataset)} ({len(loader)} batches/epoch, splits={list(SPLITS)})")

    pipe = load_pipeline(DECOVTON_MODEL_DIR, DECOVTON_UNET_SUBFOLDER, torch.float32, VAE_MODEL_DIR, SCHEDULER_MODEL_DIR)
    unet, vae, scheduler = pipe.unet, pipe.vae, pipe.scheduler
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    vae.eval()
    add_lora(unet, args.rank)
    if args.grad_checkpointing:
        unet.enable_gradient_checkpointing()
    unet.train()
    lora_params = [p for p in unet.parameters() if p.requires_grad]
    print(f"==== Trainable LoRA params: {sum(p.numel() for p in lora_params) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-2)

    loss_path = run_dir / "loss.csv"
    step = 0
    progress = tqdm(total=args.steps, desc="train")
    with loss_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        while step < args.steps:
            for batch in loader:
                with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                    loss = training_loss(unet, vae, scheduler, batch, args.garment_dropout)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                step += 1
                writer.writerow([step, f"{loss.item():.6f}"])
                f.flush()
                progress.update(1)
                progress.set_postfix(loss=f"{loss.item():.4f}")
                if step % args.save_every == 0:
                    ckpt_dir = run_dir / "checkpoints" / f"step_{step:05d}"
                    save_lora(unet, ckpt_dir)
                    (ckpt_dir / "config.json").write_text(config_text)
                if step == args.steps:
                    break
    progress.close()

    lora_dir = run_dir / "lora"
    save_lora(unet, lora_dir)
    (lora_dir / "config.json").write_text(config_text)
    print(f"==== Final LoRA: {lora_dir}")
    print(f"==== Total time: {(time.perf_counter() - t0) / 60:.2f} min")


if __name__ == "__main__":
    main()

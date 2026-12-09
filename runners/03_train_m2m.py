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
    HEIGHT,
    SCHEDULER_MODEL_DIR,
    VAE_MODEL_DIR,
    WIDTH,
)
from fashion_diffusion.decovton import load_pipeline
from fashion_diffusion.finetune import LORA_TARGET_MODULES, M2MTrainDataset, add_lora, mean_loss, save_lora, save_loss_plot, training_loss
from fashion_diffusion.m2m import teacher_config_path
from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR, OUTPUTS_DIR, TEACHER_GT_DIR

PLOT_EVERY = 20

IO_LAYOUT = (
    "Input:\n"
    f"  train pairs: {DATA_DIR}/train_pairs.txt  (person1 person2) — used for optimization\n"
    f"  test pairs:  {DATA_DIR}/test_pairs.txt   — final split loss only\n"
    f"  person1:     {DATA_DIR}/{{split}}/image/<person1>.jpg\n"
    f"  mask:        {AUTOMASK_WORN_DIR}/{{split}}/agnostic/outputs/<person1_stem>.png  (step 01)\n"
    f"  worn cloth:  {AUTOMASK_WORN_DIR}/{{split}}/worn_cloth/outputs/<person2_stem>.png  (step 01)\n"
    f"  teacher GT:  {TEACHER_GT_DIR}/{{split}}/outputs/<person1_stem>__<person2_stem>.png  (step 02)\n"
    "\n"
    "Output (under OUTPUTS_DIR):\n"
    f"  run:         {OUTPUTS_DIR}/03_train_m2m_<experiment_name>_<YYYYMMDD_HHMMSS>/\n"
    "               config.json, loss.png, final_loss.csv,\n"
    "               checkpoints/step_XXXXX/{unet_lora.safetensors,config.json},\n"
    "               lora/{unet_lora.safetensors,config.json}  (pass to 04_eval_m2m --lora-dir)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 03: LoRA finetune of the DeCo-VTON UNet for m2m on the train split. Condition = person1 agnostic + person2 worn cloth; target = s2m teacher image from step 02. Plots mean batch loss every 20 steps; writes full train/test mean loss before and after training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=IO_LAYOUT,
    )
    parser.add_argument("--experiment-name", type=str, required=True, help="Experiment name used in the output directory")
    parser.add_argument("--n", type=int, default=-1, help="Number of pairs from each split pair list (first N lines); -1 = all. Training uses train only; test is used for final_loss.csv")
    parser.add_argument("--steps", type=int, default=2000, help="Optimizer steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate for LoRA params")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (lora_alpha = rank)")
    parser.add_argument("--garment-dropout", type=float, default=0.1, help="Probability of dropping the garment condition per sample (garment-free guidance)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (data order, noise, timesteps, dropout)")
    parser.add_argument("--save-every", type=int, default=500, help="Save a LoRA checkpoint every N steps")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=False, help="Enable UNet gradient checkpointing (less memory, slower)")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    torch.manual_seed(args.seed)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUTS_DIR / f"03_train_m2m_{args.experiment_name}_{stamp}"
    run_dir.mkdir(parents=True)
    print("==== Inputs / Outputs")
    print(IO_LAYOUT)
    print(f"==== Run dir: {run_dir}")
    print(f"==== Device: {DEVICE}")
    teacher_config = json.loads(teacher_config_path().read_text())

    config = {
        "experiment_name": args.experiment_name,
        "protocol": "m2m",
        "train_splits": ["train"],
        "n": args.n,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "rank": args.rank,
        "lora_target_modules": LORA_TARGET_MODULES,
        "garment_dropout": args.garment_dropout,
        "seed": args.seed,
        "height": HEIGHT,
        "width": WIDTH,
        "save_every": args.save_every,
        "plot_every": PLOT_EVERY,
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

    train_dataset = M2MTrainDataset(args.n, splits=("train",))
    test_dataset = M2MTrainDataset(args.n, splits=("test",))
    loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.num_workers)
    train_eval_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
    test_eval_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
    print(f"==== Train pairs: {len(train_dataset)} ({len(loader)} batches/epoch, split=train)")
    print(f"==== Final-eval pairs: train={len(train_dataset)} test={len(test_dataset)}")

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

    print("==== Computing train/test mean loss before training")
    train_before = mean_loss(unet, vae, scheduler, train_eval_loader)
    test_before = mean_loss(unet, vae, scheduler, test_eval_loader)
    print(f"==== Before loss: train={train_before:.6f} test={test_before:.6f}")

    plot_path = run_dir / "loss.png"
    plot_steps: list[int] = []
    plot_mean_losses: list[float] = []
    window_losses: list[float] = []
    step = 0
    progress = tqdm(total=args.steps, desc="train")
    while step < args.steps:
        for batch in loader:
            with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                loss = training_loss(unet, vae, scheduler, batch, args.garment_dropout)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step()
            step += 1
            batch_loss = loss.item()
            window_losses.append(batch_loss)
            if len(window_losses) == PLOT_EVERY or step == args.steps:
                mean_batch_loss = sum(window_losses) / len(window_losses)
                plot_steps.append(step)
                plot_mean_losses.append(mean_batch_loss)
                save_loss_plot(plot_steps, plot_mean_losses, plot_path, len(loader))
                progress.set_postfix(loss=f"{mean_batch_loss:.4f}")
                window_losses.clear()
            else:
                progress.set_postfix(loss=f"{batch_loss:.4f}")
            progress.update(1)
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

    print("==== Computing train/test mean loss after training")
    train_after = mean_loss(unet, vae, scheduler, train_eval_loader)
    test_after = mean_loss(unet, vae, scheduler, test_eval_loader)
    final_loss_path = run_dir / "final_loss.csv"
    with final_loss_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "before", "after"])
        writer.writerow(["train", f"{train_before:.6f}", f"{train_after:.6f}"])
        writer.writerow(["test", f"{test_before:.6f}", f"{test_after:.6f}"])
    print(f"==== After loss: train={train_after:.6f} test={test_after:.6f}")
    print(f"==== Final loss CSV: {final_loss_path}")
    print(f"==== Loss plot: {plot_path}")
    print(f"==== Total time: {(time.perf_counter() - t0) / 60:.2f} min")


if __name__ == "__main__":
    main()

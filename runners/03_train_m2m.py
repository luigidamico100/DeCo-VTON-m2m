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
from fashion_diffusion.m2m import SPLITS, teacher_config_path
from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR, OUTPUTS_DIR, TEACHER_GT_DIR

IO_LAYOUT = (
    "Input:\n"
    f"  train pairs: {DATA_DIR}/train_pairs.txt  (person1 person2) — used for optimization\n"
    f"  test pairs:  {DATA_DIR}/test_pairs.txt   — held-out loss only\n"
    f"  person1:     {DATA_DIR}/{{split}}/image/<person1>.jpg\n"
    f"  mask:        {AUTOMASK_WORN_DIR}/{{split}}/agnostic/outputs/<person1_stem>.png  (step 01)\n"
    f"  worn cloth:  {AUTOMASK_WORN_DIR}/{{split}}/worn_cloth/outputs/<person2_stem>.png  (step 01)\n"
    f"  teacher GT:  {TEACHER_GT_DIR}/{{split}}/outputs/<person1_stem>__<person2_stem>.png  (step 02)\n"
    "\n"
    "Output (under OUTPUTS_DIR):\n"
    f"  run:         {OUTPUTS_DIR}/03_train_m2m_<experiment_name>_<YYYYMMDD_HHMMSS>/\n"
    "               config.json, loss.csv, loss.png,\n"
    "               checkpoints/step_XXXXX/{unet_lora.safetensors,config.json},\n"
    "               lora/{unet_lora.safetensors,config.json}  (pass to 04_eval_m2m --lora-dir)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 03: LoRA finetune of the DeCo-VTON UNet for m2m on the train split only. Condition = person1 agnostic + person2 worn cloth; target = g2m teacher image from step 02. Test split is held out for loss curves.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=IO_LAYOUT,
    )
    parser.add_argument("--experiment-name", type=str, required=True, help="Experiment name used in the output directory")
    parser.add_argument("--n", type=int, default=-1, help="Number of pairs from each split pair list (first N lines); -1 = all. Training uses train only; test is eval-only")
    parser.add_argument("--steps", type=int, default=2000, help="Optimizer steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate for LoRA params")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (lora_alpha = rank)")
    parser.add_argument("--garment-dropout", type=float, default=0.1, help="Probability of dropping the garment condition per sample (garment-free guidance)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (data order, noise, timesteps, dropout)")
    parser.add_argument("--save-every", type=int, default=500, help="Save a LoRA checkpoint every N steps")
    parser.add_argument("--eval-every", type=int, default=20, help="Compute train/test mean loss and update loss.png every N steps")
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
        "eval_splits": list(SPLITS),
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
        "eval_every": args.eval_every,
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
    print(f"==== Eval pairs: train={len(train_dataset)} test={len(test_dataset)} (test held out)")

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
    plot_path = run_dir / "loss.png"
    eval_steps: list[int] = []
    eval_train_losses: list[float] = []
    eval_test_losses: list[float] = []
    step = 0
    progress = tqdm(total=args.steps, desc="train")
    with loss_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "batch_loss", "train_loss", "test_loss"])

        def log_eval(at_step: int) -> None:
            train_l = mean_loss(unet, vae, scheduler, train_eval_loader)
            test_l = mean_loss(unet, vae, scheduler, test_eval_loader)
            eval_steps.append(at_step)
            eval_train_losses.append(train_l)
            eval_test_losses.append(test_l)
            save_loss_plot(eval_steps, eval_train_losses, eval_test_losses, plot_path)
            return train_l, test_l

        train_l, test_l = log_eval(0)
        writer.writerow([0, "", f"{train_l:.6f}", f"{test_l:.6f}"])
        f.flush()
        progress.set_postfix(train=f"{train_l:.4f}", test=f"{test_l:.4f}")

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
                train_l_str, test_l_str = "", ""
                if step % args.eval_every == 0 or step == args.steps:
                    train_l, test_l = log_eval(step)
                    train_l_str, test_l_str = f"{train_l:.6f}", f"{test_l:.6f}"
                    progress.set_postfix(loss=f"{batch_loss:.4f}", train=f"{train_l:.4f}", test=f"{test_l:.4f}")
                else:
                    progress.set_postfix(loss=f"{batch_loss:.4f}")
                writer.writerow([step, f"{batch_loss:.6f}", train_l_str, test_l_str])
                f.flush()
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
    print(f"==== Loss plot: {plot_path}")
    print(f"==== Total time: {(time.perf_counter() - t0) / 60:.2f} min")


if __name__ == "__main__":
    main()

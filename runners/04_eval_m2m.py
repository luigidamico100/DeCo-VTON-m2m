import argparse
import csv
import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# Dependency noise during model load / first forward (not actionable in this PoC).
warnings.filterwarnings("ignore", message=r"torch\.meshgrid: in an upcoming release")
logging.getLogger("torch.fx._symbolic_trace").setLevel(logging.ERROR)

from fashion_diffusion.config import (
    DECOVTON_MODEL_DIR,
    DECOVTON_UNET_SUBFOLDER,
    DEVICE,
    HEIGHT,
    SCHEDULER_MODEL_DIR,
    VAE_MODEL_DIR,
    WIDTH,
)
from fashion_diffusion.decovton import (
    load_pipeline,
    prepare_inputs_from_mask,
    repaint,
    run_tryon,
    save_m2m_eval_figure,
)
from fashion_diffusion.finetune import load_lora
from fashion_diffusion.m2m import SPLITS, agnostic_mask_path, load_unpaired_pairs, teacher_config_path, teacher_gt_path, worn_cloth_path
from fashion_diffusion.metrics import compute_fid_kid, compute_pair_metrics
from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR, MODEL_WEIGHTS_DIR, OUTPUTS_DIR, TEACHER_GT_DIR

DTYPE = torch.float16
# Generation settings that must match the step-02 teacher config for m2m scoring to be comparable.
TEACHER_MATCH_KEYS = ["seed", "num_inference_steps", "guidance_scale", "height", "width", "repaint"]

IO_LAYOUT = (
    "Input (unpaired + automask):\n"
    f"  person1:    {DATA_DIR}/{{split}}/image/<person1>.jpg\n"
    f"  mask:       {AUTOMASK_WORN_DIR}/{{split}}/agnostic/outputs/<person1_stem>.png  (step 01)\n"
    f"  worn cloth: {AUTOMASK_WORN_DIR}/{{split}}/worn_cloth/outputs/<person2_stem>.png  (step 01)\n"
    f"  GT:         {TEACHER_GT_DIR}/{{split}}/outputs/<person1_stem>__<person2_stem>.png  (step 02)\n"
    "\n"
    "Output (under OUTPUTS_DIR):\n"
    f"  experiment: {OUTPUTS_DIR}/04_eval_m2m_<base_model|finetuned_model>_<experiment_name>_<YYYYMMDD_HHMMSS>/\n"
    "              config.json, metrics.csv, mean_metrics.csv,\n"
    "              {train,test}/visualizations/<name>.png  (person1|agnostic / person2|worn cloth 2 / prediction|GT),\n"
    "              {train,test}/outputs/{{pred,gt}}/<name>.png"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 04: batch DeCo-VTON m2m eval on train and test (try-on + SSIM/LPIPS/L1/FID/KID). Person1 + person2 worn cloth (step 01) vs g2m teacher GT (step 02).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=IO_LAYOUT,
    )
    parser.add_argument("--experiment-name", type=str, required=True, help="Experiment name used in the output directory")
    parser.add_argument("--n", type=int, default=-1, help="Number of unpaired pairs to take from each split (first N); -1 = all")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for diffusion sampling")
    parser.add_argument("--num-inference-steps", type=int, default=5, help="Diffusion denoising steps")
    parser.add_argument("--guidance-scale", type=float, default=2.5, help="Classifier-free guidance scale")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of try-on samples per diffusion forward")
    parser.add_argument("--repaint", action=argparse.BooleanOptionalAction, default=True, help="Blend generated garment onto original person with a soft mask (default: on; use --no-repaint to disable)")
    parser.add_argument("--lora-dir", type=Path, default=None, help="LoRA dir from runners.03_train_m2m (lora/ or checkpoints/step_XXXXX/); unset = baseline DeCo-VTON UNet")
    return parser.parse_args()


def result_basename(pair_i: int, person_path: Path, cloth_path: Path) -> str:
    return f"{pair_i:05d}_{person_path.stem}__{cloth_path.stem}.png"


def load_pairs(n: int) -> list[tuple[str, Path, Path, Path, Path]]:
    """(split, person1_path, person2_path, cloth_path, gt_path) per unpaired pair across train and test."""
    pairs = []
    for split in SPLITS:
        for person1_name, person2_name in load_unpaired_pairs(split, n):
            person1_path = DATA_DIR / split / "image" / person1_name
            person2_path = DATA_DIR / split / "image" / person2_name
            cloth_path = worn_cloth_path(split, person2_name)
            gt_path = teacher_gt_path(split, person1_name, person2_name)
            for path in (person1_path, person2_path, cloth_path, gt_path, agnostic_mask_path(split, person1_name)):
                if not path.is_file():
                    raise FileNotFoundError(path)
            pairs.append((split, person1_path, person2_path, cloth_path, gt_path))
    return pairs


def masked_person_from_mask(person: Image.Image, mask_pil: Image.Image, height: int, width: int) -> Image.Image:
    person_arr = np.asarray(person.convert("RGB").resize((width, height), Image.LANCZOS), dtype=np.uint8)
    mask_arr = np.asarray(mask_pil.convert("L").resize((width, height), Image.NEAREST))
    out = person_arr.copy()
    out[mask_arr > 127] = 128
    return Image.fromarray(out, mode="RGB")


def prepare_one(split: str, person1_path: Path, person2_path: Path, cloth_path: Path, gt_path: Path) -> dict:
    person1 = Image.open(person1_path).convert("RGB")
    person2 = Image.open(person2_path).convert("RGB")
    cloth = Image.open(cloth_path).convert("RGB")
    mask_pil = Image.open(agnostic_mask_path(split, person1_path.name)).convert("L")
    condition, mask = prepare_inputs_from_mask(person1_path, cloth_path, mask_pil)
    agnostic = masked_person_from_mask(person1, mask_pil, HEIGHT, WIDTH)
    return {
        "person1": person1,
        "person2": person2,
        "cloth": cloth,
        "gt": Image.open(gt_path).convert("RGB"),
        "agnostic": agnostic,
        "mask_pil": mask_pil,
        "condition": condition,
        "mask": mask,
    }


def save_one(prepared: dict, result: Image.Image, person1_path: Path, cloth_path: Path, visualization_path: Path, pred_path: Path, gt_path: Path) -> dict:
    metrics = compute_pair_metrics(result, prepared["gt"])
    figure_title = f"DeCo-VTON · m2m\nPerson: {person1_path.name}  |  Cloth: {cloth_path.name}"
    save_m2m_eval_figure(
        prepared["person1"],
        prepared["agnostic"],
        prepared["person2"],
        prepared["cloth"],
        result,
        prepared["gt"],
        visualization_path,
        figure_title,
        "prediction",
        "GT",
    )
    result.save(pred_path)
    prepared["gt"].resize((WIDTH, HEIGHT), Image.LANCZOS).save(gt_path)
    return metrics


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    teacher_config = json.loads(teacher_config_path().read_text())
    eval_values = {
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "height": HEIGHT,
        "width": WIDTH,
        "repaint": args.repaint,
    }
    for key in TEACHER_MATCH_KEYS:
        if teacher_config[key] != eval_values[key]:
            raise ValueError(f"m2m eval {key}={eval_values[key]} does not match step-02 teacher {key}={teacher_config[key]}")

    model_kind = "finetuned_model" if args.lora_dir else "base_model"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = OUTPUTS_DIR / f"04_eval_m2m_{model_kind}_{args.experiment_name}_{stamp}"
    experiment_dir.mkdir(parents=True)

    visualization_dirs = {}
    pred_dirs = {}
    gt_dirs = {}
    for split in SPLITS:
        visualization_dirs[split] = experiment_dir / split / "visualizations"
        visualization_dirs[split].mkdir(parents=True)
        pred_dirs[split] = experiment_dir / split / "outputs" / "pred"
        pred_dirs[split].mkdir(parents=True)
        gt_dirs[split] = experiment_dir / split / "outputs" / "gt"
        gt_dirs[split].mkdir(parents=True)
    metrics_path = experiment_dir / "metrics.csv"

    config = {
        "experiment_name": args.experiment_name,
        "protocol": "m2m",
        "model_kind": model_kind,
        "n": args.n,
        "splits": list(SPLITS),
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "mask_path": "automask",
        "height": HEIGHT,
        "width": WIDTH,
        "batch_size": args.batch_size,
        "repaint": args.repaint,
        "automask_worn_dir": str(AUTOMASK_WORN_DIR),
        "teacher_gt_dir": str(TEACHER_GT_DIR),
        "teacher_config": teacher_config,
        "model_weights_dir": str(MODEL_WEIGHTS_DIR),
        "decovton_model_dir": str(DECOVTON_MODEL_DIR),
        "decovton_unet_subfolder": DECOVTON_UNET_SUBFOLDER,
        "lora_dir": str(args.lora_dir) if args.lora_dir else None,
        "dtype": str(DTYPE).replace("torch.", ""),
        "device": DEVICE,
    }
    (experiment_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    print("==== Inputs / Outputs")
    print(IO_LAYOUT)
    if args.lora_dir:
        print(f"==== LoRA dir: {args.lora_dir}")
    print(f"==== Experiment dir: {experiment_dir}")
    print(f"==== Device: {DEVICE}")
    pairs = load_pairs(args.n)
    print(f"==== Pairs: {len(pairs)} (protocol=m2m, splits={list(SPLITS)}, mask_path=automask, batch_size={args.batch_size})")

    pipe = load_pipeline(DECOVTON_MODEL_DIR, DECOVTON_UNET_SUBFOLDER, DTYPE, VAE_MODEL_DIR, SCHEDULER_MODEL_DIR)
    if args.lora_dir:
        lora_rank = json.loads((args.lora_dir / "config.json").read_text())["rank"]
        print(f"==== Loading LoRA (rank={lora_rank}) from {args.lora_dir}")
        load_lora(pipe.unet, args.lora_dir, lora_rank)
        pipe.unet.to(DEVICE, DTYPE)
    pipe.set_progress_bar_config(disable=True)

    # Arrow suffixes match paper tables: ↑ higher-is-better, ↓ lower-is-better.
    fieldnames = ["index", "split", "protocol", "person", "cloth", "mask_path", "SSIM↑", "LPIPS↓", "L1↓", "visualization"]
    rows = []
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        index = 0
        for start in tqdm(range(0, len(pairs), args.batch_size), desc="try-on"):
            chunk = pairs[start : start + args.batch_size]
            prepared_list = []
            for split, person1_path, person2_path, cloth_path, gt_path in chunk:
                prepared_list.append(prepare_one(split, person1_path, person2_path, cloth_path, gt_path))
            condition = torch.cat([p["condition"] for p in prepared_list], dim=0)
            mask = torch.cat([p["mask"] for p in prepared_list], dim=0)
            results = run_tryon(
                pipe,
                condition,
                mask,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                seed=args.seed,
            )
            for j, (split, person1_path, person2_path, cloth_path, gt_path) in enumerate(chunk):
                pair_i = start + j
                result = results[j]
                prepared = prepared_list[j]
                if args.repaint:
                    result = repaint(prepared["person1"], prepared["mask_pil"], result)
                result_name = result_basename(pair_i, person1_path, cloth_path)
                visualization_rel = f"{split}/visualizations/{result_name}"
                visualization_path = visualization_dirs[split] / result_name
                pred_path = pred_dirs[split] / result_name
                gt_out_path = gt_dirs[split] / result_name
                metrics = save_one(prepared, result, person1_path, cloth_path, visualization_path, pred_path, gt_out_path)
                row = {
                    "index": index,
                    "split": split,
                    "protocol": "m2m",
                    "person": person1_path.name,
                    "cloth": cloth_path.name,
                    "mask_path": "automask",
                    "SSIM↑": metrics["SSIM"],
                    "LPIPS↓": metrics["LPIPS"],
                    "L1↓": metrics["L1"],
                    "visualization": visualization_rel,
                }
                writer.writerow(row)
                f.flush()
                rows.append(row)
                index += 1

    mean_path = experiment_dir / "mean_metrics.csv"
    mean_fieldnames = ["split", "protocol", "mask_path", "n", "SSIM↑", "LPIPS↓", "L1↓", "FID↓", "KID↓"]
    with mean_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=mean_fieldnames)
        writer.writeheader()
        for split in SPLITS:
            split_rows = [r for r in rows if r["split"] == split]
            if not split_rows:
                continue
            mean_ssim = sum(r["SSIM↑"] for r in split_rows) / len(split_rows)
            mean_lpips = sum(r["LPIPS↓"] for r in split_rows) / len(split_rows)
            mean_l1 = sum(r["L1↓"] for r in split_rows) / len(split_rows)
            split_fid_kid = compute_fid_kid(gt_dirs[split], pred_dirs[split])
            writer.writerow({
                "split": split,
                "protocol": "m2m",
                "mask_path": "automask",
                "n": len(split_rows),
                "SSIM↑": mean_ssim,
                "LPIPS↓": mean_lpips,
                "L1↓": mean_l1,
                "FID↓": split_fid_kid["FID"],
                "KID↓": split_fid_kid["KID"],
            })
            print(f"==== Mean metrics ({split}, m2m, automask, n={len(split_rows)}):")
            print(f"\tSSIM↑:  {mean_ssim:.4f}")
            print(f"\tLPIPS↓: {mean_lpips:.4f}")
            print(f"\tL1↓:    {mean_l1:.4f}")
            print(f"\tFID↓:   {split_fid_kid['FID']:.4f}")
            print(f"\tKID↓:   {split_fid_kid['KID']:.4f}")
    print(f"==== Experiment dir: {experiment_dir}")
    elapsed_min = (time.perf_counter() - t0) / 60
    print(f"==== Total time: {elapsed_min:.2f} min")


if __name__ == "__main__":
    main()

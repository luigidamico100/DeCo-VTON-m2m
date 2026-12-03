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
    SCHEDULER_MODEL_DIR,
    VAE_MODEL_DIR,
)
from fashion_diffusion.decovton import (
    agnostic_mask_from_pair,
    load_pipeline,
    prepare_inputs,
    prepare_inputs_from_mask,
    repaint,
    run_tryon,
    save_person_cloth_result,
)
from fashion_diffusion.finetune import load_lora
from fashion_diffusion.m2m import SPLITS, agnostic_mask_path, load_unpaired_pairs, teacher_config_path, teacher_gt_path, worn_cloth_path
from fashion_diffusion.metrics import compute_fid_kid, compute_pair_metrics
from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR, MODEL_WEIGHTS_DIR, OUTPUTS_DIR, TEACHER_GT_DIR

DTYPE = torch.float16
# Generation settings that must match the step-02 teacher config for m2m scoring to be comparable.
TEACHER_MATCH_KEYS = ["seed", "num_inference_steps", "guidance_scale", "height", "width", "repaint"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 04: batch DeCo-VTON eval on train and test (try-on + SSIM/LPIPS/L1/FID/KID) for protocol g2m (garment-to-model, flat cloth) or m2m (model-to-model, worn cloth vs g2m teacher).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Input, g2m (from DATA_DIR), for each of train and test:\n"
            f"  pair list:  {DATA_DIR}/{{split}}_pairs.txt\n"
            f"  person:     {DATA_DIR}/{{split}}/image/<person>.jpg  (also GT)\n"
            f"  cloth:      {DATA_DIR}/{{split}}/cloth/<cloth>.jpg\n"
            f"  agnostic:   {DATA_DIR}/{{split}}/agnostic-v3.2/<person>.jpg  (--mask-path dataset)\n"
            f"  mask:       {AUTOMASK_WORN_DIR}/{{split}}/agnostic/<person_stem>.png  (--mask-path automask, step 01)\n"
            "\n"
            "Input, m2m (unpaired + automask only):\n"
            f"  person1:    {DATA_DIR}/{{split}}/image/<person1>.jpg\n"
            f"  mask:       {AUTOMASK_WORN_DIR}/{{split}}/agnostic/<person1_stem>.png  (step 01)\n"
            f"  worn cloth: {AUTOMASK_WORN_DIR}/{{split}}/worn_cloth/<person2_stem>.png  (step 01)\n"
            f"  GT:         {TEACHER_GT_DIR}/{{split}}/<person1_stem>__<person2_stem>.png  (step 02)\n"
            "\n"
            "Output (under OUTPUTS_DIR):\n"
            f"  experiment: {OUTPUTS_DIR}/eval_tryon_<YYYYMMDD_HHMMSS>/\n"
            "              config.json, metrics.csv, mean_metrics.csv,\n"
            "              <split>_<protocol>_<pairing>_comparison_<mask_path>/,\n"
            "              single_images/<split>_<protocol>_<pairing>_<mask_path>/{pred,gt}/"
        ),
    )
    parser.add_argument("--protocol", type=str, required=True, choices=["g2m", "m2m"], help="g2m = person + flat dataset cloth, GT = person; m2m = person1 + person2 worn cloth (step 01), GT = g2m teacher (step 02)")
    parser.add_argument("--n", type=int, default=3, help="Number of pairs to take from each split pair list (first N lines); -1 = all")
    parser.add_argument("--pairing", type=str, default="both", choices=["paired", "unpaired", "both"], help="Which pairings to evaluate: unpaired from the list, paired (same-name cloth for first N people), or both. m2m requires unpaired")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for diffusion sampling")
    parser.add_argument("--num-inference-steps", type=int, default=5, help="Diffusion denoising steps")
    parser.add_argument("--guidance-scale", type=float, default=2.5, help="Classifier-free guidance scale")
    parser.add_argument("--mask-path", type=str, default="both", choices=["dataset", "automask", "both"], help="How to get the agnostic try-on mask: 'dataset' = HR-VITON agnostic-v3.2, 'automask' = step-01 AutoMasker masks, 'both' = run both. m2m requires automask")
    parser.add_argument("--height", type=int, default=512, help="Try-on input height in pixels")
    parser.add_argument("--width", type=int, default=384, help="Try-on input width in pixels")
    parser.add_argument("--batch-size", type=int, default=1, help="Number of try-on samples per diffusion forward")
    parser.add_argument("--repaint", action=argparse.BooleanOptionalAction, default=True, help="Blend generated garment onto original person with a soft mask (default: on; use --no-repaint to disable)")
    parser.add_argument("--lora-dir", type=Path, default=None, help="LoRA dir from runners.03_train_m2m (lora/ or checkpoints/step_XXXXX/); unset = baseline DeCo-VTON UNet")
    return parser.parse_args()


def resolve_mask_modes(mask_path: str) -> list[str]:
    if mask_path == "both":
        return ["dataset", "automask"]
    return [mask_path]


def comparison_dir_name(split: str, protocol: str, pairing: str, mask_mode: str) -> str:
    return f"{split}_{protocol}_{pairing}_comparison_{mask_mode}"


def single_images_mode_dir_name(split: str, protocol: str, pairing: str, mask_mode: str) -> str:
    return f"{split}_{protocol}_{pairing}_{mask_mode}"


def load_pairs(n: int, protocol: str, pairing: str, mask_modes: list[str]) -> list[tuple[str, Path, Path, Path | None, str, Path]]:
    """(split, person_path, cloth_path, dataset_agnostic_path, pairing, gt_path) per evaluated pair across train and test."""
    pairs = []
    for split in SPLITS:
        if protocol == "m2m":
            for person1_name, person2_name in load_unpaired_pairs(split, n):
                person_path = DATA_DIR / split / "image" / person1_name
                cloth_path = worn_cloth_path(split, person2_name)
                gt_path = teacher_gt_path(split, person1_name, person2_name)
                for path in (person_path, cloth_path, gt_path, agnostic_mask_path(split, person1_name)):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                pairs.append((split, person_path, cloth_path, None, "unpaired", gt_path))
            continue
        lines = (DATA_DIR / f"{split}_pairs.txt").read_text().splitlines()
        if n != -1:
            lines = lines[:n]
        modes = ["paired", "unpaired"] if pairing == "both" else [pairing]
        for mode in modes:
            for line in lines:
                person_name, listed_cloth_name = line.split()
                cloth_name = person_name if mode == "paired" else listed_cloth_name
                person_path = DATA_DIR / split / "image" / person_name
                cloth_path = DATA_DIR / split / "cloth" / cloth_name
                required = [person_path, cloth_path]
                agnostic_path = None
                if "dataset" in mask_modes:
                    agnostic_path = DATA_DIR / split / "agnostic-v3.2" / person_name
                    required.append(agnostic_path)
                if "automask" in mask_modes:
                    required.append(agnostic_mask_path(split, person_name))
                for path in required:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                pairs.append((split, person_path, cloth_path, agnostic_path, mode, person_path))
    return pairs


def masked_person_from_mask(person: Image.Image, mask_pil: Image.Image, height: int, width: int) -> Image.Image:
    person_arr = np.asarray(person.convert("RGB").resize((width, height), Image.LANCZOS), dtype=np.uint8)
    mask_arr = np.asarray(mask_pil.convert("L").resize((width, height), Image.NEAREST))
    out = person_arr.copy()
    out[mask_arr > 127] = 128
    return Image.fromarray(out, mode="RGB")


def prepare_one(split: str, person_path: Path, cloth_path: Path, agnostic_path: Path | None, gt_path: Path, mask_mode: str, args: argparse.Namespace) -> dict:
    person = Image.open(person_path).convert("RGB")
    cloth = Image.open(cloth_path).convert("RGB")
    if mask_mode == "dataset":
        condition, mask = prepare_inputs(person_path, cloth_path, agnostic_path, height=args.height, width=args.width)
        agnostic = Image.open(agnostic_path).convert("RGB")
        mask_pil = agnostic_mask_from_pair(person, agnostic, args.height, args.width)
        agnostic_title = "Agnostic (dataset)"
        mask_title = "Mask (from dataset agnostic)"
    elif mask_mode == "automask":
        mask_pil = Image.open(agnostic_mask_path(split, person_path.name)).convert("L")
        condition, mask = prepare_inputs_from_mask(person_path, cloth_path, mask_pil, height=args.height, width=args.width)
        agnostic = masked_person_from_mask(person, mask_pil, args.height, args.width)
        agnostic_title = "Agnostic (automask, step 01)"
        mask_title = "Mask (automask, step 01)"
    else:
        raise ValueError(f"Unknown mask_mode: {mask_mode}")
    return {
        "person": person,
        "cloth": cloth,
        "gt": Image.open(gt_path).convert("RGB"),
        "agnostic": agnostic,
        "mask_pil": mask_pil,
        "condition": condition,
        "mask": mask,
        "agnostic_title": agnostic_title,
        "mask_title": mask_title,
    }


def save_one(prepared: dict, result: Image.Image, person_path: Path, cloth_path: Path, pairing: str, mask_mode: str, with_ssim: bool, comparison_path: Path, pred_path: Path, gt_path: Path, args: argparse.Namespace) -> dict:
    metrics = compute_pair_metrics(result, prepared["gt"])
    header = f"DeCo-VTON · {args.protocol} · {pairing.capitalize()} try-on · {mask_mode}"
    sample = f"Person: {person_path.name}  |  Cloth: {cloth_path.name}"
    if with_ssim:
        scores = f"SSIM={metrics['SSIM']:.3f}  LPIPS={metrics['LPIPS']:.3f}  L1={metrics['L1']:.3f}"
    else:
        scores = f"LPIPS={metrics['LPIPS']:.3f}  L1={metrics['L1']:.3f}"
    figure_title = f"{header}\n{sample}\n{scores}"
    if args.protocol == "m2m":
        person_title, cloth_title = "Teacher GT (g2m, step 02)", "Worn cloth (step 01)"
    else:
        person_title, cloth_title = "Person", "Cloth"
    save_person_cloth_result(prepared["gt"], prepared["cloth"], prepared["agnostic"], prepared["mask_pil"], result, comparison_path, person_title, cloth_title, prepared["agnostic_title"], prepared["mask_title"], figure_title)
    result.save(pred_path)
    prepared["gt"].resize((args.width, args.height), Image.LANCZOS).save(gt_path)
    return metrics


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    print(f"==== Device: {DEVICE}")
    teacher_config = None
    if args.protocol == "m2m":
        if args.pairing != "unpaired":
            raise ValueError("--protocol m2m requires --pairing unpaired")
        if args.mask_path != "automask":
            raise ValueError("--protocol m2m requires --mask-path automask")
        teacher_config = json.loads(teacher_config_path().read_text())
        for key in TEACHER_MATCH_KEYS:
            if teacher_config[key] != getattr(args, key):
                raise ValueError(f"m2m eval {key}={getattr(args, key)} does not match step-02 teacher {key}={teacher_config[key]}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = OUTPUTS_DIR / f"eval_tryon_{stamp}"
    experiment_dir.mkdir(parents=True)

    mask_modes = resolve_mask_modes(args.mask_path)
    pairing_modes = ["paired", "unpaired"] if args.pairing == "both" else [args.pairing]
    single_images_dir = experiment_dir / "single_images"
    single_images_dir.mkdir()
    comparison_dirs = {}
    pred_dirs = {}
    gt_dirs = {}
    for split in SPLITS:
        for pairing in pairing_modes:
            for mask_mode in mask_modes:
                key = (split, pairing, mask_mode)
                comparison_dirs[key] = experiment_dir / comparison_dir_name(split, args.protocol, pairing, mask_mode)
                comparison_dirs[key].mkdir()
                mode_dir = single_images_dir / single_images_mode_dir_name(split, args.protocol, pairing, mask_mode)
                mode_dir.mkdir()
                pred_dirs[key] = mode_dir / "pred"
                pred_dirs[key].mkdir()
                gt_dirs[key] = mode_dir / "gt"
                gt_dirs[key].mkdir()
    metrics_path = experiment_dir / "metrics.csv"

    config = {
        "protocol": args.protocol,
        "n": args.n,
        "splits": list(SPLITS),
        "pairing": args.pairing,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "mask_path": args.mask_path,
        "height": args.height,
        "width": args.width,
        "batch_size": args.batch_size,
        "repaint": args.repaint,
        "automask_worn_dir": str(AUTOMASK_WORN_DIR),
        "teacher_gt_dir": str(TEACHER_GT_DIR) if args.protocol == "m2m" else None,
        "teacher_config": teacher_config,
        "model_weights_dir": str(MODEL_WEIGHTS_DIR),
        "decovton_model_dir": str(DECOVTON_MODEL_DIR),
        "decovton_unet_subfolder": DECOVTON_UNET_SUBFOLDER,
        "lora_dir": str(args.lora_dir) if args.lora_dir else None,
        "dtype": str(DTYPE).replace("torch.", ""),
        "device": DEVICE,
    }
    (experiment_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    print(f"==== Experiment dir: {experiment_dir}")
    pairs = load_pairs(args.n, args.protocol, args.pairing, mask_modes)
    print(f"==== Pairs: {len(pairs)} (protocol={args.protocol}, splits={list(SPLITS)}, pairing={args.pairing}, mask_path={args.mask_path}, batch_size={args.batch_size})")

    pipe = load_pipeline(DECOVTON_MODEL_DIR, DECOVTON_UNET_SUBFOLDER, DTYPE, VAE_MODEL_DIR, SCHEDULER_MODEL_DIR)
    if args.lora_dir:
        lora_rank = json.loads((args.lora_dir / "config.json").read_text())["rank"]
        print(f"==== Loading LoRA (rank={lora_rank}) from {args.lora_dir}")
        load_lora(pipe.unet, args.lora_dir, lora_rank)
        pipe.unet.to(DEVICE, DTYPE)
    pipe.set_progress_bar_config(disable=True)

    jobs = []
    for pair_i, (split, person_path, cloth_path, agnostic_path, pairing, gt_path) in enumerate(pairs):
        for mask_mode in mask_modes:
            jobs.append((pair_i, split, person_path, cloth_path, agnostic_path, pairing, gt_path, mask_mode))

    # Arrow suffixes match paper tables: ↑ higher-is-better, ↓ lower-is-better.
    fieldnames = ["index", "split", "protocol", "person", "cloth", "pairing", "mask_path", "SSIM↑", "LPIPS↓", "L1↓", "comparison"]
    rows = []
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        index = 0
        for start in tqdm(range(0, len(jobs), args.batch_size), desc="try-on"):
            chunk = jobs[start : start + args.batch_size]
            prepared_list = []
            for pair_i, split, person_path, cloth_path, agnostic_path, pairing, gt_path, mask_mode in chunk:
                prepared_list.append(prepare_one(split, person_path, cloth_path, agnostic_path, gt_path, mask_mode, args))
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
            for j, (pair_i, split, person_path, cloth_path, agnostic_path, pairing, gt_path, mask_mode) in enumerate(chunk):
                result = results[j]
                if args.repaint:
                    prepared = prepared_list[j]
                    result = repaint(prepared["person"], prepared["mask_pil"], result)
                result_name = f"{pair_i:05d}_{person_path.stem}__{cloth_path.stem}.png"
                key = (split, pairing, mask_mode)
                dir_name = comparison_dir_name(split, args.protocol, pairing, mask_mode)
                comparison_rel = f"{dir_name}/{result_name}"
                comparison_path = comparison_dirs[key] / result_name
                pred_path = pred_dirs[key] / result_name
                gt_out_path = gt_dirs[key] / result_name
                # Paper reports SSIM only for paired g2m; the m2m teacher GT is pixel-aligned with person1, so SSIM applies too.
                with_ssim = pairing == "paired" or args.protocol == "m2m"
                metrics = save_one(prepared_list[j], result, person_path, cloth_path, pairing, mask_mode, with_ssim, comparison_path, pred_path, gt_out_path, args)
                row = {
                    "index": index,
                    "split": split,
                    "protocol": args.protocol,
                    "person": person_path.name,
                    "cloth": cloth_path.name,
                    "pairing": pairing,
                    "mask_path": mask_mode,
                    "SSIM↑": metrics["SSIM"] if with_ssim else "",
                    "LPIPS↓": metrics["LPIPS"],
                    "L1↓": metrics["L1"],
                    "comparison": comparison_rel,
                }
                writer.writerow(row)
                f.flush()
                rows.append(row)
                index += 1

    mean_path = experiment_dir / "mean_metrics.csv"
    mean_fieldnames = ["split", "protocol", "pairing", "mask_path", "n", "SSIM↑", "LPIPS↓", "L1↓", "FID↓", "KID↓"]
    with mean_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=mean_fieldnames)
        writer.writeheader()
        for split in SPLITS:
            for pairing in pairing_modes:
                for mask_mode in mask_modes:
                    key = (split, pairing, mask_mode)
                    mode_rows = [r for r in rows if r["split"] == split and r["pairing"] == pairing and r["mask_path"] == mask_mode]
                    if not mode_rows:
                        continue
                    with_ssim = pairing == "paired" or args.protocol == "m2m"
                    mean_lpips = sum(r["LPIPS↓"] for r in mode_rows) / len(mode_rows)
                    mean_l1 = sum(r["L1↓"] for r in mode_rows) / len(mode_rows)
                    mean_ssim = ""
                    if with_ssim:
                        mean_ssim = sum(r["SSIM↑"] for r in mode_rows) / len(mode_rows)
                    set_metrics = compute_fid_kid(gt_dirs[key], pred_dirs[key])
                    writer.writerow({
                        "split": split,
                        "protocol": args.protocol,
                        "pairing": pairing,
                        "mask_path": mask_mode,
                        "n": len(mode_rows),
                        "SSIM↑": mean_ssim,
                        "LPIPS↓": mean_lpips,
                        "L1↓": mean_l1,
                        "FID↓": set_metrics["FID"],
                        "KID↓": set_metrics["KID"],
                    })
                    print(f"==== Mean metrics ({split}, {args.protocol}, {pairing}, {mask_mode}, n={len(mode_rows)}):")
                    if with_ssim:
                        print(f"\tSSIM↑:  {mean_ssim:.4f}")
                    print(f"\tLPIPS↓: {mean_lpips:.4f}")
                    print(f"\tL1↓:    {mean_l1:.4f}")
                    print(f"\tFID↓:   {set_metrics['FID']:.4f}")
                    print(f"\tKID↓:   {set_metrics['KID']:.4f}")
    print(f"==== Experiment dir: {experiment_dir}")
    elapsed_min = (time.perf_counter() - t0) / 60
    print(f"==== Total time: {elapsed_min:.2f} min")


if __name__ == "__main__":
    main()

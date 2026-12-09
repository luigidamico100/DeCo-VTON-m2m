import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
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
from fashion_diffusion.decovton import load_pipeline, masked_person_from_mask, prepare_inputs_from_mask, repaint, run_tryon, save_person_cloth_result
from fashion_diffusion.m2m import SPLITS, agnostic_mask_path, load_unpaired_pairs, teacher_config_path, teacher_gt_path, teacher_gt_visualization_path
from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR, TEACHER_GT_DIR

DTYPE = torch.float16

IO_LAYOUT = (
    "Input, for each of train and test:\n"
    f"  pair list:  {DATA_DIR}/{{split}}_pairs.txt  (person1 person2)\n"
    f"  person1:    {DATA_DIR}/{{split}}/image/<person1>.jpg\n"
    f"  flat cloth: {DATA_DIR}/{{split}}/cloth/<person2>.jpg\n"
    f"  mask:       {AUTOMASK_WORN_DIR}/{{split}}/agnostic/outputs/<person1_stem>.png  (step 01)\n"
    "\n"
    "Output:\n"
    f"  teacher GT: {TEACHER_GT_DIR}/{{split}}/outputs/<person1_stem>__<person2_stem>.png\n"
    f"  GT viz:     {TEACHER_GT_DIR}/{{split}}/visualizations/<person1_stem>__<person2_stem>.png  (person|cloth / agnostic|mask | large teacher GT)\n"
    f"  config:     {TEACHER_GT_DIR}/config.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 02: s2m (Shop2Model) teacher GTs for train and test. Frozen baseline DeCo-VTON on person1 (step 01 agnostic mask) + flat cloth of person2, for every unpaired pair.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=IO_LAYOUT,
    )
    parser.add_argument("--n", type=int, default=-1, help="Number of pairs to take from each split pair list (first N lines); -1 = all")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for diffusion sampling")
    parser.add_argument("--num-inference-steps", type=int, default=5, help="Diffusion denoising steps")
    parser.add_argument("--guidance-scale", type=float, default=2.5, help="Classifier-free guidance scale")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of try-on samples per diffusion forward")
    parser.add_argument("--repaint", action=argparse.BooleanOptionalAction, default=True, help="Blend generated garment onto person1 with a soft mask (default: on; use --no-repaint to disable)")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    print("==== Inputs / Outputs")
    print(IO_LAYOUT)
    print(f"==== Device: {DEVICE}")
    TEACHER_GT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "protocol": "s2m",
        "splits": list(SPLITS),
        "n": args.n,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "height": HEIGHT,
        "width": WIDTH,
        "batch_size": args.batch_size,
        "repaint": args.repaint,
        "automask_worn_dir": str(AUTOMASK_WORN_DIR),
        "decovton_model_dir": str(DECOVTON_MODEL_DIR),
        "decovton_unet_subfolder": DECOVTON_UNET_SUBFOLDER,
        "lora_dir": None,
        "dtype": str(DTYPE).replace("torch.", ""),
        "device": DEVICE,
    }
    teacher_config_path().write_text(json.dumps(config, indent=2) + "\n")

    pipe = load_pipeline(DECOVTON_MODEL_DIR, DECOVTON_UNET_SUBFOLDER, DTYPE, VAE_MODEL_DIR, SCHEDULER_MODEL_DIR)
    pipe.set_progress_bar_config(disable=True)
    for split in SPLITS:
        (TEACHER_GT_DIR / split / "outputs").mkdir(parents=True, exist_ok=True)
        (TEACHER_GT_DIR / split / "visualizations").mkdir(parents=True, exist_ok=True)
        pairs = load_unpaired_pairs(split, args.n)
        for person1_name, person2_name in pairs:
            for path in (DATA_DIR / split / "image" / person1_name, DATA_DIR / split / "cloth" / person2_name, agnostic_mask_path(split, person1_name)):
                if not path.is_file():
                    raise FileNotFoundError(path)
        print(f"==== Pairs: {len(pairs)} (split={split})")
        for start in tqdm(range(0, len(pairs), args.batch_size), desc=f"teacher s2m/{split}"):
            chunk = pairs[start : start + args.batch_size]
            persons, cloths, masks, conditions, mask_tensors = [], [], [], [], []
            for person1_name, person2_name in chunk:
                person_path = DATA_DIR / split / "image" / person1_name
                cloth_path = DATA_DIR / split / "cloth" / person2_name
                mask_pil = Image.open(agnostic_mask_path(split, person1_name)).convert("L")
                condition, mask = prepare_inputs_from_mask(person_path, cloth_path, mask_pil)
                persons.append(Image.open(person_path).convert("RGB"))
                cloths.append(Image.open(cloth_path).convert("RGB"))
                masks.append(mask_pil)
                conditions.append(condition)
                mask_tensors.append(mask)
            results = run_tryon(pipe, torch.cat(conditions, dim=0), torch.cat(mask_tensors, dim=0), num_inference_steps=args.num_inference_steps, guidance_scale=args.guidance_scale, seed=args.seed)
            for j, (person1_name, person2_name) in enumerate(chunk):
                result = results[j]
                if args.repaint:
                    result = repaint(persons[j], masks[j], result)
                result.save(teacher_gt_path(split, person1_name, person2_name))
                agnostic = masked_person_from_mask(persons[j], masks[j], HEIGHT, WIDTH)
                save_person_cloth_result(
                    persons[j],
                    cloths[j],
                    agnostic,
                    masks[j],
                    result,
                    teacher_gt_visualization_path(split, person1_name, person2_name),
                    "person",
                    "cloth",
                    "agnostic person",
                    "mask",
                    "teacher GT",
                    f"{Path(person1_name).stem}__{Path(person2_name).stem}",
                )
    print(f"==== Total time: {(time.perf_counter() - t0) / 60:.2f} min")


if __name__ == "__main__":
    main()

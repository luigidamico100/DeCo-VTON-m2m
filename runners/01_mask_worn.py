import argparse

from tqdm import tqdm

from fashion_diffusion.agnostic_mask import mask_and_worn_cloth_from_agnostic, save_input_output_figure
from fashion_diffusion.m2m import (
    SPLITS,
    agnostic_mask_path,
    agnostic_mask_visualization_path,
    load_unpaired_pairs,
    worn_cloth_path,
    worn_cloth_visualization_path,
)
from fashion_diffusion.paths import DATA_DIR, MASK_WORN_DIR

IO_LAYOUT = (
    "Input (from DATA_DIR), for each of train and test:\n"
    f"  pair list:  {DATA_DIR}/{{split}}_pairs.txt  (person1 person2)\n"
    f"  person:     {DATA_DIR}/{{split}}/image/<person>.jpg\n"
    f"  agnostic:   {DATA_DIR}/{{split}}/agnostic-v3.2/<person>.jpg\n"
    "\n"
    "Output:\n"
    f"  masks:      {MASK_WORN_DIR}/{{split}}/agnostic/outputs/<person_stem>.png\n"
    f"  mask viz:   {MASK_WORN_DIR}/{{split}}/agnostic/visualizations/<person_stem>.png\n"
    f"  worn cloth: {MASK_WORN_DIR}/{{split}}/worn_cloth/outputs/<person_stem>.png\n"
    f"  cloth viz:  {MASK_WORN_DIR}/{{split}}/worn_cloth/visualizations/<person_stem>.png"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 01: upper-body agnostic masks and worn cloth on light-gray (HR-VITON cloth BG) for every person in the first N pairs of train and test (person1 and person2 columns). Derived from HR-VITON image + agnostic-v3.2.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=IO_LAYOUT,
    )
    parser.add_argument("--n", type=int, default=-1, help="Number of pairs to take from each split pair list (first N lines); -1 = all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("==== Inputs / Outputs")
    print(IO_LAYOUT)
    for split in SPLITS:
        pairs = load_unpaired_pairs(split, args.n)
        person_names = list(dict.fromkeys(name for pair in pairs for name in pair))
        for kind in ("agnostic", "worn_cloth"):
            (MASK_WORN_DIR / split / kind / "outputs").mkdir(parents=True, exist_ok=True)
            (MASK_WORN_DIR / split / kind / "visualizations").mkdir(parents=True, exist_ok=True)
        print(f"==== Persons: {len(person_names)} (from {len(pairs)} pairs, split={split})")
        for name in tqdm(person_names, desc=f"mask+worn/{split}"):
            person_path = DATA_DIR / split / "image" / name
            agnostic_path = DATA_DIR / split / "agnostic-v3.2" / name
            if not person_path.is_file():
                raise FileNotFoundError(person_path)
            if not agnostic_path.is_file():
                raise FileNotFoundError(agnostic_path)
            mask_pil, cloth_pil = mask_and_worn_cloth_from_agnostic(person_path, agnostic_path)
            mask_pil = mask_pil.convert("L")
            mask_pil.save(agnostic_mask_path(split, name))
            save_input_output_figure(person_path, mask_pil, agnostic_mask_visualization_path(split, name), "agnostic mask")
            cloth_pil.save(worn_cloth_path(split, name))
            save_input_output_figure(person_path, cloth_pil, worn_cloth_visualization_path(split, name), "worn cloth")


if __name__ == "__main__":
    main()

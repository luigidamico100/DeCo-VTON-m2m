import argparse

from tqdm import tqdm

from fashion_diffusion.agnostic_mask import MASK_DEVICE, extract_worn_cloth, generate_agnostic_mask, load_automasker
from fashion_diffusion.config import CATVTON_MODEL_DIR
from fashion_diffusion.m2m import SPLITS, agnostic_mask_path, load_unpaired_pairs, worn_cloth_path
from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 01: AutoMasker (DensePose+SCHP) upper-body agnostic masks and worn cloth on white for every person in the first N pairs of train and test (person1 and person2 columns).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Input (from DATA_DIR), for each of train and test:\n"
            f"  pair list:  {DATA_DIR}/{{split}}_pairs.txt  (person1 person2)\n"
            f"  person:     {DATA_DIR}/{{split}}/image/<person>.jpg\n"
            "\n"
            "Output:\n"
            f"  masks:      {AUTOMASK_WORN_DIR}/{{split}}/agnostic/<person_stem>.png\n"
            f"  worn cloth: {AUTOMASK_WORN_DIR}/{{split}}/worn_cloth/<person_stem>.png"
        ),
    )
    parser.add_argument("--n", type=int, default=-1, help="Number of pairs to take from each split pair list (first N lines); -1 = all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"==== Device: {MASK_DEVICE}")
    automasker = load_automasker(CATVTON_MODEL_DIR)
    for split in SPLITS:
        pairs = load_unpaired_pairs(split, args.n)
        person_names = list(dict.fromkeys(name for pair in pairs for name in pair))
        (AUTOMASK_WORN_DIR / split / "agnostic").mkdir(parents=True, exist_ok=True)
        (AUTOMASK_WORN_DIR / split / "worn_cloth").mkdir(parents=True, exist_ok=True)
        print(f"==== Output dir: {AUTOMASK_WORN_DIR / split}")
        print(f"==== Persons: {len(person_names)} (from {len(pairs)} pairs, split={split})")
        for name in tqdm(person_names, desc=f"automask+worn/{split}"):
            person_path = DATA_DIR / split / "image" / name
            generate_agnostic_mask(automasker, person_path, mask_type="upper").convert("L").save(agnostic_mask_path(split, name))
            extract_worn_cloth(automasker, person_path, mask_type="upper").save(worn_cloth_path(split, name))


if __name__ == "__main__":
    main()

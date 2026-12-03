from pathlib import Path

from fashion_diffusion.paths import AUTOMASK_WORN_DIR, DATA_DIR, TEACHER_GT_DIR

SPLITS = ("train", "test")


def load_unpaired_pairs(split: str, n: int) -> list[tuple[str, str]]:
    """(person1_name, person2_name) from the first N lines of {split}_pairs.txt; -1 = all."""
    lines = (DATA_DIR / f"{split}_pairs.txt").read_text().splitlines()
    if n != -1:
        lines = lines[:n]
    return [tuple(line.split()) for line in lines]


def agnostic_mask_path(split: str, person_name: str) -> Path:
    return AUTOMASK_WORN_DIR / split / "agnostic" / "outputs" / f"{Path(person_name).stem}.png"


def agnostic_mask_visualization_path(split: str, person_name: str) -> Path:
    return AUTOMASK_WORN_DIR / split / "agnostic" / "visualizations" / f"{Path(person_name).stem}.png"


def worn_cloth_path(split: str, person_name: str) -> Path:
    return AUTOMASK_WORN_DIR / split / "worn_cloth" / "outputs" / f"{Path(person_name).stem}.png"


def worn_cloth_visualization_path(split: str, person_name: str) -> Path:
    return AUTOMASK_WORN_DIR / split / "worn_cloth" / "visualizations" / f"{Path(person_name).stem}.png"


def teacher_gt_path(split: str, person1_name: str, person2_name: str) -> Path:
    return TEACHER_GT_DIR / split / "outputs" / f"{Path(person1_name).stem}__{Path(person2_name).stem}.png"


def teacher_gt_visualization_path(split: str, person1_name: str, person2_name: str) -> Path:
    return TEACHER_GT_DIR / split / "visualizations" / f"{Path(person1_name).stem}__{Path(person2_name).stem}.png"


def teacher_config_path() -> Path:
    return TEACHER_GT_DIR / "config.json"

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from fashion_diffusion.decovton import save_gt_vs_predictions
from fashion_diffusion.m2m import SPLITS
from fashion_diffusion.paths import DATA_DIR, OUTPUTS_DIR

IO_LAYOUT = (
    "Input (two step-04 experiment dirs):\n"
    "  base model:      <base_model_dir>/{train,test}/outputs/{pred,gt}/<name>.png\n"
    "  finetuned model: <finetuned_model_dir>/{train,test}/outputs/{pred,gt}/<name>.png\n"
    "  metrics:         <dir>/metrics.csv  (SSIM/LPIPS/L1 for panel titles)\n"
    f"  person1/person2: {DATA_DIR}/{{split}}/image/…\n"
    "\n"
    "Output (under OUTPUTS_DIR):\n"
    f"  experiment: {OUTPUTS_DIR}/05_compare_<protocol>_<experiment_name>_<YYYYMMDD_HHMMSS>/\n"
    "              config.json,\n"
    "              {train,test}/<name>.png"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 05: compare two step-04 eval runs (base model vs finetuned model). Figures: person1|person2 / base|finetuned|GT.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=IO_LAYOUT,
    )
    parser.add_argument("--experiment-name", type=str, required=True, help="Experiment name used in the output directory")
    parser.add_argument("--base-model-dir", type=Path, required=True, help="Step-04 eval dir with model_kind=base_model")
    parser.add_argument("--finetuned-model-dir", type=Path, required=True, help="Step-04 eval dir with model_kind=finetuned_model")
    return parser.parse_args()


def load_eval_config(eval_dir: Path, expected_kind: str) -> dict:
    config_path = eval_dir / "config.json"
    if not eval_dir.is_dir():
        raise FileNotFoundError(eval_dir)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text())
    if config["model_kind"] != expected_kind:
        raise ValueError(f"{eval_dir}: model_kind={config['model_kind']} (expected {expected_kind})")
    for split in SPLITS:
        pred_dir = eval_dir / split / "outputs" / "pred"
        gt_dir = eval_dir / split / "outputs" / "gt"
        if not pred_dir.is_dir():
            raise FileNotFoundError(pred_dir)
        if not gt_dir.is_dir():
            raise FileNotFoundError(gt_dir)
    return config


def list_png_names(dir_path: Path) -> set[str]:
    if not dir_path.is_dir():
        raise FileNotFoundError(dir_path)
    return {p.name for p in dir_path.iterdir() if p.is_file() and p.suffix == ".png"}


def load_metrics_by_basename(eval_dir: Path) -> dict[str, dict]:
    metrics_path = eval_dir / "metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    by_name = {}
    with metrics_path.open(newline="") as f:
        for row in csv.DictReader(f):
            basename = Path(row["visualization"]).name
            by_name[basename] = row
    return by_name


def format_scores(row: dict) -> str:
    ssim = row["SSIM↑"]
    lpips = float(row["LPIPS↓"])
    l1 = float(row["L1↓"])
    if ssim == "":
        return f"LPIPS={lpips:.3f}  L1={l1:.3f}"
    return f"SSIM={float(ssim):.3f}  LPIPS={lpips:.3f}  L1={l1:.3f}"


def load_person1_person2(protocol: str, split: str, person_name: str, cloth_name: str) -> tuple[Image.Image, Image.Image]:
    person1 = Image.open(DATA_DIR / split / "image" / person_name).convert("RGB")
    if protocol == "m2m":
        person2 = Image.open(DATA_DIR / split / "image" / f"{Path(cloth_name).stem}.jpg").convert("RGB")
    else:
        person2 = Image.open(DATA_DIR / split / "cloth" / cloth_name).convert("RGB")
    return person1, person2


def main() -> None:
    args = parse_args()
    base_model_dir = args.base_model_dir.resolve()
    finetuned_model_dir = args.finetuned_model_dir.resolve()
    base_model_config = load_eval_config(base_model_dir, "base_model")
    finetuned_model_config = load_eval_config(finetuned_model_dir, "finetuned_model")
    if base_model_config["protocol"] != finetuned_model_config["protocol"]:
        raise ValueError(f"protocol mismatch: base_model={base_model_config['protocol']} finetuned_model={finetuned_model_config['protocol']}")
    protocol = base_model_config["protocol"]

    base_model_metrics = load_metrics_by_basename(base_model_dir)
    finetuned_model_metrics = load_metrics_by_basename(finetuned_model_dir)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = OUTPUTS_DIR / f"05_compare_{protocol}_{args.experiment_name}_{stamp}"
    experiment_dir.mkdir(parents=True)
    print("==== Inputs / Outputs")
    print(IO_LAYOUT)
    print(f"  base model:      {base_model_dir}")
    print(f"  finetuned model: {finetuned_model_dir}")
    print(f"==== Experiment dir: {experiment_dir}")

    split_counts = {}
    for split in SPLITS:
        base_model_pred_dir = base_model_dir / split / "outputs" / "pred"
        base_model_gt_dir = base_model_dir / split / "outputs" / "gt"
        finetuned_model_pred_dir = finetuned_model_dir / split / "outputs" / "pred"
        finetuned_model_gt_dir = finetuned_model_dir / split / "outputs" / "gt"
        base_model_preds = list_png_names(base_model_pred_dir)
        finetuned_model_preds = list_png_names(finetuned_model_pred_dir)
        if base_model_preds != finetuned_model_preds:
            only_base_model = sorted(base_model_preds - finetuned_model_preds)
            only_finetuned_model = sorted(finetuned_model_preds - base_model_preds)
            raise ValueError(f"{split}: pred basenames differ (only_base_model={only_base_model[:5]}, only_finetuned_model={only_finetuned_model[:5]})")
        base_model_gts = list_png_names(base_model_gt_dir)
        finetuned_model_gts = list_png_names(finetuned_model_gt_dir)
        if base_model_gts != base_model_preds:
            raise ValueError(f"{split}: base model gt/pred basenames differ")
        if finetuned_model_gts != finetuned_model_preds:
            raise ValueError(f"{split}: finetuned model gt/pred basenames differ")

        out_split_dir = experiment_dir / split
        out_split_dir.mkdir()
        names = sorted(base_model_preds)
        for name in tqdm(names, desc=f"compare/{split}"):
            if name not in base_model_metrics:
                raise KeyError(f"missing metrics row for {name} in {base_model_dir / 'metrics.csv'}")
            if name not in finetuned_model_metrics:
                raise KeyError(f"missing metrics row for {name} in {finetuned_model_dir / 'metrics.csv'}")
            base_row = base_model_metrics[name]
            ft_row = finetuned_model_metrics[name]
            person1, person2 = load_person1_person2(protocol, split, base_row["person"], base_row["cloth"])
            figure_title = f"{protocol} · {split}\nPerson: {base_row['person']}  |  Cloth: {base_row['cloth']}"
            base_model_title = f"base model\n{format_scores(base_row)}"
            finetuned_model_title = f"finetuned model\n{format_scores(ft_row)}"
            save_gt_vs_predictions(
                person1,
                person2,
                Image.open(base_model_pred_dir / name).convert("RGB"),
                Image.open(finetuned_model_pred_dir / name).convert("RGB"),
                Image.open(base_model_gt_dir / name).convert("RGB"),
                out_split_dir / name,
                figure_title,
                base_model_title,
                finetuned_model_title,
            )
        split_counts[split] = len(names)

    config = {
        "experiment_name": args.experiment_name,
        "protocol": protocol,
        "base_model_dir": str(base_model_dir),
        "finetuned_model_dir": str(finetuned_model_dir),
        "splits": list(SPLITS),
        "split_counts": split_counts,
        "n_figures": sum(split_counts.values()),
        "base_model_config": base_model_config,
        "finetuned_model_config": finetuned_model_config,
    }
    (experiment_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"==== Experiment dir: {experiment_dir}")
    print(f"==== Figures: {sum(split_counts.values())} ({split_counts})")


if __name__ == "__main__":
    main()

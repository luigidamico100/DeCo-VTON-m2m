# Fashion Diffusion: DeCo-VTON Shop2Model → Model2Model

Proof of concept that adapts [DeCo-VTON](https://github.com/Levinna/DeCo-VTON) from **Shop2Model (s2m)** to **Model2Model (m2m)** virtual try-on via LoRA distillation. Not a paper. The m2m model is on Hugging Face and ready to use: [luigidam100/DeCo-VTON-m2m](https://huggingface.co/luigidam100/DeCo-VTON-m2m).

![HuggingFace m2m LoRA](https://img.shields.io/badge/%F0%9F%A4%97_HuggingFace-m2m_LoRA-yellow) ![Base DeCo-VTON](https://img.shields.io/badge/Base-DeCo--VTON-blueviolet) ![Data HR-VITON](https://img.shields.io/badge/Data-HR--VITON-lightgrey)

## Index

- [Overview](#-overview)
- [Installation](#️-installation)
- [Pipeline](#-pipeline)
  - [Data Preparation](#data-preparation)
  - [Step 01 — Agnostic masks and worn-cloth extraction](#step-01--agnostic-masks-and-worn-cloth-extraction)
  - [Step 02 — Teacher Shop2Model targets](#step-02--teacher-shop2model-targets)
  - [Step 03 — Model2Model LoRA fine-tuning](#step-03--model2model-lora-fine-tuning)
  - [Step 04 — Model2Model evaluation](#step-04--model2model-evaluation)
  - [Step 05 — Compare base vs finetuned](#step-05--compare-base-vs-finetuned)
  - [Using the Released LoRA](#using-the-released-lora)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)
- [Citation](#citation)

## 🔍 Overview

![Base DeCo-VTON (s2m) vs fine-tuned DeCo-VTON (m2m)](assets/schema.png)

[DeCo-VTON](https://github.com/Levinna/DeCo-VTON) is a diffusion virtual try-on model trained for **Shop2Model (s2m)**: given a person image and a flat in-shop garment photo, it generates that person wearing the garment.

This project targets **Model2Model (m2m)**: person1 + person2 (garment worn on person2) → person1 wearing person2's garment. Worn cloth is a distribution shift relative to the flat product shots DeCo-VTON was trained on (folds, occlusion, lighting, pose).

**Approach:** LoRA-finetune the DeCo-VTON UNet by distilling a frozen s2m teacher into an m2m student.

- **Teacher (frozen, s2m):** person1 agnostic + flat in-shop cloth of person2 → try-on target.
- **Student (LoRA, m2m):** person1 agnostic + worn cloth extracted from person2 → regressed onto the teacher target.

The target is the teacher output, not the real person image, so the student learns to read worn cloth the way the teacher reads flat cloth. LoRA (rank 16 by default) is applied to the UNet self-attention projections at 512×384 (VITON-HD-512 checkpoint).

Released m2m LoRA weights: [luigidam100/DeCo-VTON-m2m](https://huggingface.co/luigidam100/DeCo-VTON-m2m).

## 🛠️ Installation

```bash
git clone https://github.com/luigidamico100/DeCo-VTON-m2m.git
cd DeCo-VTON-m2m
git clone https://github.com/Levinna/DeCo-VTON.git    # vendored locally, git-ignored
pip install -r requirements.txt                       # includes -e . and -e ./DeCo-VTON
```

`requirements.txt` installs this package (`fashion_diffusion`, `runners`) and DeCo-VTON (`decovton`) as editable installs. Tested on Python 3.12 with an NVIDIA GPU; install the PyTorch build matching your CUDA version first if needed.

### Paths

All data roots are read from `.env` by `fashion_diffusion/paths.py`. Copy `.env.example` to `.env` and set:

| Variable | Content |
|----------|---------|
| `DATA_DIR` | HR-VITON dataset root |
| `PROCESSED_DIR` | Step 01 / 02 outputs (masks, worn cloth, s2m teacher GTs) |
| `OUTPUTS_DIR` | Step 03 / 04 / 05 experiment runs |
| `MODEL_WEIGHTS_DIR` | Model weights (DeCo-VTON, SD VAE, SD inpainting scheduler) |

Missing weights are downloaded from Hugging Face into `MODEL_WEIGHTS_DIR` on first load and reused afterward (`fashion_diffusion/weights.py`).

## 🚀 Pipeline

### Data Preparation

The [HR-VITON](https://github.com/sangyun884/HR-VITON) dataset is required. Every step processes both `train` and `test`, using the unpaired pair lists (`person1 person2` per line):

```text
HR-VITON/
├── train_pairs.txt
├── test_pairs.txt
└── {train,test}/
    ├── image/           # person images
    ├── cloth/           # flat in-shop cloth (s2m teacher input)
    └── agnostic-v3.2/   # person with garment region filled (step 01 input)
```

The pipeline is strictly sequential: each step reads only what previous steps wrote to disk and fails if a file is missing. A full example sequence with concrete flags is in `runners/run_all.txt`.

### Step 01 — Agnostic masks and worn-cloth extraction

For every person in the pair lists, derive an upper-body agnostic mask from the person image vs HR-VITON `agnostic-v3.2`, and extract the worn garment onto a light-gray background (HR-VITON cloth background).

```bash
python -m runners.01_mask_worn \
  --n N
```

`--n` selects the first N pairs per split (`-1` = all). Same meaning in later steps.

Output: `PROCESSED_DIR/01_mask_worn/{train,test}/{agnostic,worn_cloth}/{outputs,visualizations}/<person>.png`.

### Step 02 — Teacher Shop2Model targets

Run frozen baseline DeCo-VTON in s2m mode on person1 (step 01 mask) + the flat in-shop cloth of person2. Teacher images are saved as m2m targets, with a shared `config.json` (seed, steps, guidance, repaint) that later sampling must match.

```bash
python -m runners.02_teacher_s2m_gt \
  --n N \
  --seed SEED \
  --num-inference-steps STEPS \
  --guidance-scale SCALE \
  --batch-size BATCH \
  --repaint | --no-repaint
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--seed` | `42` | RNG seed for diffusion sampling (must match step 04) |
| `--num-inference-steps` | `5` | Diffusion denoising steps (must match step 04) |
| `--guidance-scale` | `2.5` | Classifier-free guidance scale (must match step 04) |
| `--repaint` / `--no-repaint` | on | Soft-mask blend of the generated garment onto person1 |

Output: `PROCESSED_DIR/02_teacher_s2m_gt/{train,test}/{outputs,visualizations}/<person1>__<person2>.png` + `config.json`.

### Step 03 — Model2Model LoRA fine-tuning

LoRA-finetune the DeCo-VTON UNet on the train split. The student condition is person1's agnostic panel concatenated with person2's worn cloth; the target is the step 02 teacher image. Train and test mean loss are computed before and after training.

```bash
python -m runners.03_train_m2m \
  --experiment-name NAME \
  --n N \
  --steps STEPS \
  --batch-size BATCH \
  --lr LR \
  --rank RANK \
  --garment-dropout P \
  --seed SEED \
  --save-every N \
  --num-workers N \
  --grad-checkpointing | --no-grad-checkpointing
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--steps` | `2000` | Optimizer steps |
| `--batch-size` | `4` | Training batch size |
| `--lr` | `1e-4` | AdamW learning rate for LoRA params |
| `--rank` | `16` | LoRA rank (`lora_alpha = rank`) |
| `--garment-dropout` | `0.1` | Probability of dropping the garment condition (garment-free guidance) |
| `--save-every` | `500` | Save a LoRA checkpoint every N steps |
| `--grad-checkpointing` / `--no-grad-checkpointing` | off | UNet gradient checkpointing (less memory, slower) |

Output: `OUTPUTS_DIR/03_train_m2m_<NAME>_<stamp>/` with `config.json`, `loss.png`, `final_loss.csv`, `checkpoints/step_XXXXX/`, and the final `lora/` (`unet_lora.safetensors` + `config.json`).

### Step 04 — Model2Model evaluation

Runs m2m try-on on train and test (person1 + person2 worn cloth) and scores it against the step 02 teacher GT. Without `--lora-dir` it evaluates baseline DeCo-VTON; with it, the finetuned student. Seed, steps, guidance, resolution, and repaint must match the teacher `config.json`, otherwise the run fails.

- Per pair (`metrics.csv`): SSIM ↑, LPIPS ↓ (AlexNet), L1 ↓.
- Per split (`mean_metrics.csv`): mean SSIM / LPIPS / L1, plus FID ↓ and KID ×1000 ↓ (clean-fid) between teacher GT and predictions.

```bash
python -m runners.04_eval_m2m \
  --experiment-name NAME \
  --n N \
  --seed SEED \
  --num-inference-steps STEPS \
  --guidance-scale SCALE \
  --batch-size BATCH \
  --repaint | --no-repaint \
  --lora-dir PATH
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--lora-dir` | unset | LoRA folder from step 03 (`lora/` or `checkpoints/step_XXXXX/`); unset = baseline DeCo-VTON |
| `--seed` / `--num-inference-steps` / `--guidance-scale` / `--repaint` | same as step 02 | Must match step 02 teacher `config.json` |

Each run writes `OUTPUTS_DIR/04_eval_m2m_{base_model,finetuned_model}_<NAME>_<stamp>/` and prints its path as `==== Experiment dir: <path>`.

### Step 05 — Compare base vs finetuned

Pairs two step 04 runs (base vs finetuned) and renders side-by-side figures (person1 | person2 / base | finetuned | GT, with per-pair scores).

```bash
python -m runners.05_compare_eval \
  --experiment-name NAME \
  --base-model-dir PATH \
  --finetuned-model-dir PATH
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--base-model-dir` | *(required)* | Step 04 eval dir with `model_kind=base_model` |
| `--finetuned-model-dir` | *(required)* | Step 04 eval dir with `model_kind=finetuned_model` |

Output: `OUTPUTS_DIR/05_compare_<protocol>_<NAME>_<stamp>/{train,test}/<name>.png` + `config.json`.

### Using the Released LoRA

Download the released m2m LoRA and pass its folder to step 04 with `--lora-dir`:

```bash
hf download luigidam100/DeCo-VTON-m2m unet_lora.safetensors config.json --local-dir ./checkpoints/DeCo-VTON-m2m
python -m runners.04_eval_m2m --experiment-name NAME --n N --lora-dir ./checkpoints/DeCo-VTON-m2m
```

## 📊 Results

Qualitative comparison on HR-VITON model-to-model: person1 + worn cloth of person2. Each triplet shows inputs (person | garment source), **Base DeCo-VTON**, and **Finetuned DeCo-VTON**.

![Base DeCo-VTON vs Finetuned DeCo-VTON on m2m](assets/results.png)

The base model often leaves waist / hem artifacts when reading worn cloth (ghost patches, broken garment edges). The LoRA-finetuned student cleans those up and keeps garment identity and body layout more coherent.

## 📂 Project Structure

```
DeCo-VTON-m2m/
├── fashion_diffusion/
│   ├── paths.py            # data / output / weights roots from .env
│   ├── config.py           # device, resolution, model dirs
│   ├── weights.py          # HF downloads into MODEL_WEIGHTS_DIR
│   ├── agnostic_mask.py    # dataset agnostic mask + worn-cloth extraction
│   ├── decovton.py         # DeCo-VTON pipeline, try-on, repaint, figures
│   ├── m2m.py              # pair lists and step 01/02 file paths
│   ├── finetune.py         # m2m dataset, LoRA, training loss
│   ├── metrics.py          # SSIM / LPIPS / L1 / FID / KID
│   └── eda/
├── runners/
│   ├── 01_mask_worn.py
│   ├── 02_teacher_s2m_gt.py
│   ├── 03_train_m2m.py
│   ├── 04_eval_m2m.py
│   ├── 05_compare_eval.py
│   └── run_all.txt
├── notebooks/
│   ├── EDA/
│   └── playground/
├── assets/                 # overview schema + results figure
├── schema/                 # block scheme (draw.io)
├── figures/                # README step figures
├── DeCo-VTON/              # local clone of upstream DeCo-VTON (git-ignored)
├── data/
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 📄 License

This repository does not ship its own license file. It builds on components with non-commercial terms:

- **DeCo-VTON** code: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); model weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **HR-VITON / VITON-HD** data: non-commercial use, per the original dataset terms.

The released m2m LoRA is derived from DeCo-VTON weights trained on this data and inherits those non-commercial restrictions.

## 🙏 Acknowledgements

- [DeCo-VTON](https://github.com/Levinna/DeCo-VTON): base try-on mode.
- [HR-VITON](https://github.com/sangyun884/HR-VITON): dataset.

## Citation

This PoC has no associated paper. If you use it, please cite the works it builds on:

```bibtex
@article{na2025rethinking,
  title={Rethinking Garment Conditioning in Diffusion-based Virtual Try-On: Decouple, Don't Denoise},
  author={Na, Kihyun and Choi, Jinyoung and Kim, Injung},
  journal={arXiv preprint arXiv:2511.18775},
  year={2025}
}

@inproceedings{lee2022hrviton,
  title={High-Resolution Virtual Try-On with Misalignment and Occlusion-Handled Conditions},
  author={Lee, Sangyun and Gu, Gyojung and Park, Sunghyun and Choi, Seunghwan and Choo, Jaegul},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
  year={2022}
}
```

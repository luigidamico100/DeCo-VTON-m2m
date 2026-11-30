"""GP-VTON LFGP warping (VITON-HD 512) — CUDA only.

Produces a warped garment PIL for DeCo-VTON `warped_garment` conditioning.
Requires the official GP-VTON VITON-HD-512 data pack and warp checkpoint (see paths.gpvton_*).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from fashion_diffusion.config import GPVTON_CLOTH_TYPE, GPVTON_RESOLUTION


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GP-VTON warping requires CUDA (cupy correlation kernels). No CUDA device is available.")


def _build_opt(dataroot: Path, pairs_txt: Path, resolution: int) -> SimpleNamespace:
    return SimpleNamespace(
        name="gpvton_warp_single",
        gpu_ids=[0],
        num_gpus=1,
        batchSize=1,
        dataroot=str(dataroot),
        warproot="",
        image_pairs_txt=str(pairs_txt),
        resize_or_crop="None",
        isTrain=False,
        no_flip=True,
        no_dynamic_mask=True,
        resolution=resolution,
        dataset="vitonhd",
        loadSize=resolution,
        fineSize=resolution,
        label_nc=14,
        input_nc=3,
        output_nc=3,
        n_downsample_global=4,
        n_local_enhancers=1,
        netG="global",
        lr=0.00005,
        niter_decay=50,
        verbose=False,
        local_rank=0,
    )


def load_warp_model(checkpoint_path: Path):
    """Load AFWM_Vitonhd_lrarms on CUDA from a PBAFN warp checkpoint."""
    _require_cuda()
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    from models.afwm import AFWM_Vitonhd_lrarms
    from models.networks import load_checkpoint_parallel

    opt = SimpleNamespace(lr=0.00005, niter_decay=50, verbose=False)
    model = AFWM_Vitonhd_lrarms(opt, 51)
    model.cuda()
    load_checkpoint_parallel(model, str(checkpoint_path))
    model.eval()
    return model


def _write_single_pair_txt(path: Path, person_name: str, cloth_name: str, cloth_type: str) -> None:
    path.write_text(f"{person_name} {cloth_name} {cloth_type}\n", encoding="utf-8")


def _batch_from_pair(dataroot: Path, person_name: str, cloth_name: str, cloth_type: str, resolution: int) -> dict:
    from data.aligned_dataset_vitonhd import AlignedDataset

    with tempfile.TemporaryDirectory(prefix="gpvton_pairs_") as tmp:
        pairs_txt = Path(tmp) / "single_pair.txt"
        _write_single_pair_txt(pairs_txt, person_name, cloth_name, cloth_type)
        opt = _build_opt(dataroot, pairs_txt, resolution)
        dataset = AlignedDataset()
        dataset.initialize(opt, mode="test")
        if len(dataset) < 1:
            raise RuntimeError(f"No pairs loaded from {pairs_txt} under dataroot={dataroot}")
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        return next(iter(loader))


@torch.no_grad()
def warp_garment(
    model,
    person_name: str,
    cloth_name: str,
    dataroot: Path,
    cloth_type: str = GPVTON_CLOTH_TYPE,
    resolution: int = GPVTON_RESOLUTION,
) -> Image.Image:
    """Run LFGP warping for one pair; return warped cloth as RGB PIL (H x W)."""
    _require_cuda()
    dataroot = Path(dataroot)
    data = _batch_from_pair(dataroot, person_name, cloth_name, cloth_type, resolution)

    pre_clothes_edge = data["edge"].cuda()
    clothes = data["color"].cuda() * pre_clothes_edge
    pose = data["pose"].cuda()
    preserve_mask3 = data["preserve_mask3"].cuda()

    size = data["color"].size()
    densepose = torch.cuda.FloatTensor(size[0], 25, size[2], size[3]).zero_()
    densepose = densepose.scatter_(1, data["densepose"].data.long().cuda(), 1.0)
    densepose = densepose * 2.0 - 1.0

    left_cloth_sleeve_mask = data["flat_clothes_left_mask"].cuda()
    cloth_torso_mask = data["flat_clothes_middle_mask"].cuda()
    right_cloth_sleeve_mask = data["flat_clothes_right_mask"].cuda()
    clothes_left = clothes * left_cloth_sleeve_mask
    clothes_torso = clothes * cloth_torso_mask
    clothes_right = clothes * right_cloth_sleeve_mask
    cloth_parse_for_d = data["flat_clothes_label"].cuda()

    if resolution != 512:
        raise ValueError(f"Only resolution=512 warping is supported here; got {resolution}")

    concat = torch.cat([densepose, pose, preserve_mask3], 1)
    flow_out = model(
        concat,
        clothes,
        pre_clothes_edge,
        cloth_parse_for_d,
        clothes_left,
        clothes_torso,
        clothes_right,
        left_cloth_sleeve_mask,
        cloth_torso_mask,
        right_cloth_sleeve_mask,
        preserve_mask3,
    )
    last_flow, *_, seg_list = flow_out

    bz = pose.size(0)
    left_last_flow = last_flow[0:bz]
    torso_last_flow = last_flow[bz : 2 * bz]
    right_last_flow = last_flow[2 * bz :]

    left_warped = F.grid_sample(clothes_left, left_last_flow.permute(0, 2, 3, 1), mode="bilinear", padding_mode="zeros")
    torso_warped = F.grid_sample(clothes_torso, torso_last_flow.permute(0, 2, 3, 1), mode="bilinear", padding_mode="zeros")
    right_warped = F.grid_sample(clothes_right, right_last_flow.permute(0, 2, 3, 1), mode="bilinear", padding_mode="zeros")

    softmax = torch.nn.Softmax(dim=1)
    seg_preds = torch.argmax(softmax(seg_list[-1]), dim=1)[:, None, ...].float()
    left_mask = (seg_preds[0] == 1).float()
    torso_mask = (seg_preds[0] == 2).float()
    right_mask = (seg_preds[0] == 3).float()

    warped = left_warped[0] * left_mask + torso_warped[0] * torso_mask + right_warped[0] * right_mask
    warped = warped * (1 - preserve_mask3[0])

    rgb = ((warped.permute(1, 2, 0).detach().cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def show_warped_inputs(
    person_path: Path,
    cloth_path: Path,
    warped: Image.Image | None = None,
    densepose_path: Path | None = None,
    parse_path: Path | None = None,
) -> None:
    import io

    import matplotlib.pyplot as plt
    from IPython.display import Image as IPyImage
    from IPython.display import display

    panels: list[tuple[str, Image.Image]] = [
        ("person", Image.open(person_path).convert("RGB")),
        ("cloth", Image.open(cloth_path).convert("RGB")),
    ]
    if densepose_path is not None:
        panels.append(("densepose", Image.open(densepose_path)))
    if parse_path is not None:
        panels.append(("parse", Image.open(parse_path)))
    if warped is not None:
        panels.append(("warped", warped))

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    display(IPyImage(data=buf.getvalue()))

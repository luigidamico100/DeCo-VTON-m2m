from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from fashion_diffusion.config import DEVICE


def pairing_label(person_path: Path, cloth_path: Path) -> str:
    if Path(person_path).stem == Path(cloth_path).stem:
        return "paired"
    return "unpaired"


def _pil_to_tensor(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    rgb = image.convert("RGB").resize(size, Image.LANCZOS)
    return torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)



def compute_pair_metrics(pred: Image.Image, gt: Image.Image) -> dict[str, float]:
    # Compare at model output resolution (paper / CatVTON 512 eval): resize GT to pred, never upscale pred to native GT.
    width, height = pred.convert("RGB").size
    pred_t = _pil_to_tensor(pred, (width, height)).to(DEVICE)
    gt_t = _pil_to_tensor(gt, (width, height)).to(DEVICE)

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(DEVICE)

    ssim = ssim_metric(pred_t, gt_t).item()
    lpips = lpips_metric(pred_t, gt_t).item()
    l1 = F.l1_loss(pred_t, gt_t).item()
    return {"SSIM": ssim, "LPIPS": lpips, "L1": l1}


def compute_fid_kid(gt_dir: Path, pred_dir: Path) -> dict[str, float]:
    # clean-fid still calls scipy.linalg.sqrtm(..., disp=False) and unpacks a
    # (matrix, info) tuple; SciPy >=1.16 dropped both. Patch before compute.
    from cleanfid import fid as CleanFID
    from scipy import linalg

    def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)
        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)
        assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
        assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"
        diff = mu1 - mu2
        covmean = linalg.sqrtm(sigma1.dot(sigma2))
        if not np.isfinite(covmean).all():
            print(f"fid calculation produces singular product; adding {eps} to diagonal of cov estimates")
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                raise ValueError(f"Imaginary component {np.max(np.abs(covmean.imag))}")
            covmean = covmean.real
        return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)

    CleanFID.frechet_distance = frechet_distance

    return {
        "FID": CleanFID.compute_fid(str(gt_dir), str(pred_dir), device=DEVICE, num_workers=0),
        "KID": CleanFID.compute_kid(str(gt_dir), str(pred_dir), device=DEVICE, num_workers=0) * 1000,
    }


def format_pair_metrics_report(label: str, metrics: dict[str, float]) -> str:
    lines = [
        f"==== Pair metrics ({label}):",
        f"\tSSIM:  {metrics['SSIM']:.4f}",
        f"\tLPIPS: {metrics['LPIPS']:.4f}",
        f"\tL1:    {metrics['L1']:.4f}",
    ]
    return "\n".join(lines)


def print_pair_metrics(person_path: Path, cloth_path: Path, result: Image.Image) -> dict[str, float]:
    label = pairing_label(person_path, cloth_path)
    gt = Image.open(person_path).convert("RGB")
    metrics = compute_pair_metrics(result, gt)
    print(format_pair_metrics_report(label, metrics))
    return metrics

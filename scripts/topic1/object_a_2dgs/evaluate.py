from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def psnr(gt: np.ndarray, pred: np.ndarray) -> float:
    mse = float(np.mean((gt - pred) ** 2))
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2DGS train-view reprojection.")
    parser.add_argument("--render-dir", required=True, type=Path, help="Directory containing gt/ and renders/.")
    parser.add_argument("--output", type=Path, default=None, help="Optional metrics text file.")
    args = parser.parse_args()

    gt_dir = args.render_dir / "gt"
    render_dir = args.render_dir / "renders"
    if not gt_dir.exists():
        raise FileNotFoundError(f"Missing gt directory: {gt_dir}")
    if not render_dir.exists():
        raise FileNotFoundError(f"Missing renders directory: {render_dir}")

    try:
        from skimage.metrics import structural_similarity
    except Exception as exc:  # pragma: no cover - dependency check for CLI use
        raise RuntimeError("scikit-image is required for SSIM. Install it in the 2DGS env.") from exc

    psnr_values: list[float] = []
    ssim_values: list[float] = []
    files = sorted(gt_dir.glob("*.png"))
    if not files:
        raise RuntimeError(f"No PNG files found under: {gt_dir}")

    for gt_path in files:
        pred_path = render_dir / gt_path.name
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing render for {gt_path.name}: {pred_path}")

        gt = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.float32) / 255.0
        pred = np.asarray(Image.open(pred_path).convert("RGB"), dtype=np.float32) / 255.0
        if gt.shape != pred.shape:
            raise ValueError(f"Shape mismatch for {gt_path.name}: {gt.shape} vs {pred.shape}")

        psnr_values.append(psnr(gt, pred))
        ssim_values.append(float(structural_similarity(gt, pred, channel_axis=2, data_range=1.0)))

    result = (
        f"count={len(files)}\n"
        f"psnr_mean={float(np.mean(psnr_values)):.6f}\n"
        f"ssim_mean={float(np.mean(ssim_values)):.6f}\n"
        f"psnr_median={float(np.median(psnr_values)):.6f}\n"
        f"ssim_median={float(np.median(ssim_values)):.6f}\n"
    )
    print(result, end="")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()

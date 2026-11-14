"""SAT benchmark metrics for the unintegrated AeSPa reconstruction."""

import math

import numpy as np

from util_eval import center_crop, mae, mse, nmse, psnr, ssim


def prepare_sat_images(target, final_image, shape_raw, max_value, input_scale):
    """Return SAT-cropped RSS target and AeSPa image in SAT image units."""
    if not np.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("Invalid zero-filled input scale")
    if not np.isfinite(max_value) or max_value <= 0:
        raise ValueError("Invalid volume max value")

    height, width = final_image.shape[-2:]
    sat_scale = np.float32(input_scale) * np.float32(math.sqrt(height * width))
    gt = center_crop(np.asarray(target, dtype=np.float32), shape_raw)
    pred = center_crop(
        (np.abs(final_image) * sat_scale).astype(np.float32), shape_raw
    )
    if gt.shape != pred.shape:
        raise ValueError(f"GT/prediction shape mismatch: {gt.shape} vs {pred.shape}")

    return gt, pred


def evaluate_sat(target, final_image, shape_raw, max_value, input_scale):
    """Match SAT's rss/3d/no-bgmask evaluation on volume-normalized data."""
    gt, pred = prepare_sat_images(
        target, final_image, shape_raw, max_value, input_scale
    )

    return (
        mae(gt, pred),
        mse(gt, pred),
        nmse(gt, pred),
        psnr(gt, pred, max_value),
        ssim(gt, pred, max_value),
    )

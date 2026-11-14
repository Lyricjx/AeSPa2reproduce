"""Run one SAT AeSPa slice and compare it with this copy's paired result."""

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from check_sat_data_alignment import (
    check_config, check_dataset, check_mask, compare_with_sat,
)
from compare_sat_slice_metrics import HEADER, compare, load_rows
from sat_model_ops import detect_sat_bridge_protocol
from util_eval import center_crop


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="conf/AeSPa_fastmri_knee.yaml")
    parser.add_argument("--sat-root", required=True, type=Path)
    parser.add_argument("--sat-config", required=True, type=Path)
    parser.add_argument("--slice-index", default=0, type=int)
    parser.add_argument("--candidate-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    sat_root = args.sat_root.resolve()
    sat_config = args.sat_config.resolve()
    bridge_path = sat_root / "sat" / "models" / "aespa_bridge.py"
    bridge_protocol = detect_sat_bridge_protocol(bridge_path)
    if bridge_protocol not in ("sat", "upstream"):
        raise RuntimeError(f"Unsupported SAT bridge operations: {bridge_protocol}")
    marker = args.candidate_csv.parent / "model_protocol.txt"
    candidate_protocol = (
        marker.read_text(encoding="utf-8").strip() if marker.exists()
        else "upstream"
    )
    if candidate_protocol != bridge_protocol:
        raise RuntimeError(
            f"Candidate model protocol {candidate_protocol!r} does not match "
            f"the SAT bridge {bridge_protocol!r}"
        )
    candidate_rows = load_rows(args.candidate_csv)

    cfg = OmegaConf.load(args.config)
    check_config(cfg)
    check_mask()
    original_dataset = check_dataset(cfg)
    sat_dataset, ifft2c_pt = compare_with_sat(
        original_dataset, cfg, sat_root, sat_config
    )
    if not 0 <= args.slice_index < len(sat_dataset):
        raise ValueError(f"Invalid slice index: {args.slice_index}")
    if args.slice_index not in candidate_rows:
        raise ValueError(f"Candidate CSV has no slice {args.slice_index}")

    fname, dataslice, _ = sat_dataset.slicedata.raw_samples[args.slice_index]
    volume_id = Path(fname).stem
    candidate = candidate_rows[args.slice_index]
    if (candidate["volume_id"], int(candidate["slice_in_volume"])) != (
        volume_id, dataslice
    ):
        raise ValueError(f"Candidate slice {args.slice_index} has different identity")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")

    sat_cfg = OmegaConf.load(sat_config)
    model_module = load_module(
        "_sat_aespa_single_slice", sat_root / "sat" / "models" / "aespa.py"
    )
    metric_module = load_module(
        "_sat_metric_single_slice", sat_root / "sat" / "utils" / "util_metric.py"
    )
    model = model_module.AeSPaRecon(sat_cfg).eval()
    x, full_kspace, mask_cat, max_value, shape_raw = sat_dataset[args.slice_index]
    device = torch.device("cuda:0")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        full_kspace = full_kspace.unsqueeze(0).to(device)
        coil_image = torch.view_as_complex(ifft2c_pt(full_kspace).contiguous())
        target = torch.sqrt(torch.sum(torch.abs(coil_image) ** 2, dim=1))
        target = target.unsqueeze(1)
        prediction = model(x.unsqueeze(0).to(device), mask_cat.unsqueeze(0).to(device))

    crop_shape = shape_raw.cpu().numpy()
    gt = center_crop(target[0].cpu().numpy(), crop_shape)
    pred = center_crop(prediction[0].cpu().numpy(), crop_shape)
    if gt.shape != pred.shape:
        raise RuntimeError(f"SAT target/prediction shapes differ: {gt.shape}, {pred.shape}")
    maxval = max_value.item()
    values = [
        metric_module.mae(gt, pred),
        metric_module.mse(gt, pred),
        metric_module.nmse(gt, pred),
        metric_module.psnr(gt, pred, maxval),
        metric_module.ssim(gt, pred, maxval),
    ]
    np.save(args.output_dir / "target.npy", gt)
    np.save(args.output_dir / "reconstruction.npy", pred)
    csv_path = args.output_dir / "slice_metrics.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerow([args.slice_index, volume_id, dataslice, *values])

    print(f"SAT single-slice metrics: {csv_path}", flush=True)
    compare(csv_path, args.candidate_csv)


if __name__ == "__main__":
    main()

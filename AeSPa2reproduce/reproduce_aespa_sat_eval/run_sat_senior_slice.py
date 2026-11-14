"""Evaluate the senior AeSPa model on one actual SAT benchmark slice."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from check_sat_data_alignment import (
    check_config, check_dataset, check_mask, compare_with_sat,
)
from compare_sat_slice_metrics import HEADER, compare, load_rows
from reconv1 import reconstruct_step
from sat_senior_input import make_senior_batch
from util_eval import center_crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="conf/AeSPa_fastmri_knee.yaml")
    parser.add_argument("--sat-root", required=True, type=Path)
    parser.add_argument("--sat-config", required=True, type=Path)
    parser.add_argument("--slice-index", default=0, type=int)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    if args.output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    cfg = OmegaConf.load(args.config)
    check_config(cfg)
    check_mask()
    original_dataset = check_dataset(cfg)
    sat_dataset, ifft2c_pt = compare_with_sat(
        original_dataset, cfg, args.sat_root, args.sat_config
    )
    if not 0 <= args.slice_index < len(sat_dataset):
        raise ValueError(f"Invalid slice index: {args.slice_index}")
    if args.output_dir.resolve() == Path(cfg.paths.save_folder).resolve():
        raise ValueError("Do not overwrite the senior reproduction output")

    fname, slice_in_volume, _ = sat_dataset.slicedata.raw_samples[args.slice_index]
    volume_id = Path(fname).stem
    if args.reference_csv is not None:
        reference = load_rows(args.reference_csv)
        if args.slice_index not in reference:
            raise ValueError(f"SAT reference CSV has no slice {args.slice_index}")
        row = reference[args.slice_index]
        if (row["volume_id"], int(row["slice_in_volume"])) != (
            volume_id, slice_in_volume
        ):
            raise ValueError("SAT reference CSV has a different slice identity")

    batch, mask_2d, target, _, _ = make_senior_batch(
        sat_dataset, args.slice_index, ifft2c_pt, torch.device("cuda:0")
    )
    cropped_target = center_crop(target, batch["shape_raw"][0].numpy())[None]
    if args.reference_csv is not None:
        reference_target = args.reference_csv.parent / "target.npy"
        if reference_target.is_file():
            np.testing.assert_allclose(
                cropped_target, np.load(reference_target, allow_pickle=False),
                rtol=1e-6, atol=1e-7,
            )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cfg.paths.save_folder = str(args.output_dir.resolve())
    (args.output_dir / "model_protocol.txt").write_text("upstream\n", encoding="utf-8")
    (args.output_dir / "data_protocol.txt").write_text("sat\n", encoding="utf-8")
    np.save(args.output_dir / "target.npy", cropped_target)

    values = reconstruct_step(
        cfg, batch, torch.device("cuda:0"), args.slice_index,
        eval_protocol="sat", model_protocol="upstream", mask_override=mask_2d,
        reconstruction_path=args.output_dir / "reconstruction.npy",
    )[:5]
    csv_path = args.output_dir / "slice_metrics.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerow([args.slice_index, volume_id, slice_in_volume, *values])
    print(f"SAT-data / senior-model metrics: {csv_path}", flush=True)
    if args.reference_csv is not None:
        compare(args.reference_csv, csv_path)


if __name__ == "__main__":
    main()

"""Run original AeSPa reconstruction with SAT's knee evaluation protocol."""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from check_sat_data_alignment import check_config, check_mask, check_dataset
from mridataset import MRIDataset
from reconv1 import reconstruct_step
from sat_model_ops import detect_sat_bridge_protocol


HEADER = ["slice_idx", "volume_id", "slice_in_volume", "MAE", "MSE", "NMSE", "PSNR", "SSIM"]


def read_completed(csv_path):
    if not csv_path.is_file():
        return set()
    completed = set()
    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            raise RuntimeError(f"Unexpected CSV header in {csv_path}: {reader.fieldnames}")
        for row in reader:
            index = int(row["slice_idx"])
            if index in completed:
                raise RuntimeError(f"Duplicate slice {index} in {csv_path}")
            completed.add(index)
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/AeSPa_fastmri_knee.yaml")
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--num-shards", default=4, type=int)
    parser.add_argument("--num-workers", default=4, type=int)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model-protocol", choices=("upstream", "sat"), default="upstream")
    parser.add_argument("--sat-root", help="SAT checkout to verify for --model-protocol sat")
    parser.add_argument("--max-slices", type=int, help="Run only this many pending slices for a pilot")
    args = parser.parse_args()

    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index or count")
    if args.max_slices is not None and args.max_slices < 1:
        raise ValueError("--max-slices must be positive")
    if args.model_protocol == "sat":
        if not args.sat_root:
            raise ValueError("--sat-root is required for --model-protocol sat")
        bridge_path = Path(args.sat_root) / "sat" / "models" / "aespa_bridge.py"
        actual_protocol = detect_sat_bridge_protocol(bridge_path)
        if actual_protocol != "sat":
            raise RuntimeError(
                f"SAT bridge model operations are {actual_protocol!r}, "
                "not 'sat'; do not compare mismatched model modes"
            )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU per process with CUDA_VISIBLE_DEVICES")

    cfg = OmegaConf.load(args.config)
    check_config(cfg)
    check_mask()
    cfg.hyper_params.gpu = "0"
    output_root = Path(args.output_root).resolve()
    legacy_root = Path(cfg.paths.save_folder).resolve()
    if output_root == legacy_root:
        raise ValueError("Use a new output root; do not overwrite the original AeSPa results")

    seed = 2027
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    dataset = MRIDataset(
        root=cfg.files.data_path,
        target_size=int(cfg.files.target_size),
        which_data=str(cfg.files.which_data),
        data_norm_type=str(cfg.files.data_norm_type),
    )
    # SAT pads below 15 coils, then its bridge discards those zero coils.
    # Above 15, SAT randomly selects coils; stop rather than compare different data.
    check_dataset(cfg, dataset)
    indices = list(range(args.shard_index, len(dataset), args.num_shards))
    shard_dir = output_root / f"shard_{args.shard_index:02d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.save_folder = str(shard_dir)
    csv_path = shard_dir / "slice_metrics.csv"
    protocol_path = shard_dir / "model_protocol.txt"
    if protocol_path.exists():
        recorded_protocol = protocol_path.read_text(encoding="utf-8").strip()
        if recorded_protocol != args.model_protocol:
            raise RuntimeError(
                f"{shard_dir} contains {recorded_protocol!r} model results, "
                f"not {args.model_protocol!r}"
            )
    elif csv_path.exists():
        if args.model_protocol != "upstream":
            raise RuntimeError(
                f"{csv_path} has no model-protocol record; use a new output root "
                "for SAT-model comparison"
            )
    else:
        protocol_path.write_text(args.model_protocol + "\n", encoding="utf-8")
    completed = read_completed(csv_path)
    if completed - set(indices):
        raise RuntimeError("Existing CSV has indices from a different shard layout")
    pending = [index for index in indices if index not in completed]
    if args.max_slices is not None:
        pending = pending[:args.max_slices]

    print(f"Dataset slices : {len(dataset)}")
    print(f"Shard          : {args.shard_index}/{args.num_shards}")
    print(f"Assigned       : {len(indices)}")
    print(f"Completed      : {len(completed)}")
    print(f"Pending        : {len(pending)}")
    print(f"Model protocol : {args.model_protocol}")
    print(f"Output         : {shard_dir}")

    if not csv_path.exists():
        with csv_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(HEADER)

    loader = DataLoader(
        Subset(dataset, pending), batch_size=1, shuffle=False,
        num_workers=args.num_workers,
    )
    device = torch.device("cuda:0")
    for global_index, batch in tqdm(
        zip(pending, loader), total=len(pending),
        desc=f"SAT-eval shard {args.shard_index}", unit="slice",
    ):
        mae, mse, nmse, psnr, ssim, _ = reconstruct_step(
            cfg, batch, device, global_index,
            eval_protocol="sat", model_protocol=args.model_protocol,
        )
        filename, slice_in_volume, _ = dataset.slicedata.raw_samples[global_index]
        row = [
            global_index, Path(filename).stem, slice_in_volume,
            mae, mse, nmse, psnr, ssim,
        ]
        with csv_path.open("a", newline="") as handle:
            csv.writer(handle).writerow(row)
            handle.flush()
            os.fsync(handle.fileno())

    print(f"Run complete: {csv_path}")


if __name__ == "__main__":
    main()

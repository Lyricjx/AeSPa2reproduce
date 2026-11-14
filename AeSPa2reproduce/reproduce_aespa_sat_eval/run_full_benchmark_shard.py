"""Run one non-overlapping shard using the upstream reconstruction function."""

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

from mridataset import MRIDataset
from reconv1 import reconstruct_step


HEADER = ["Slice", "PSNR2d", "SSIM2d", "PSNR3d", "SSIM3d", "NMSE"]


def read_completed(csv_path: Path):
    if not csv_path.is_file():
        return set()
    completed = set()
    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            raise RuntimeError(
                f"Unexpected CSV header in {csv_path}: {reader.fieldnames}"
            )
        for row in reader:
            index = int(row["Slice"])
            if index in completed:
                raise RuntimeError(f"Duplicate slice {index} in {csv_path}")
            completed.add(index)
    return completed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/AeSPa.yaml")
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--num-shards", default=4, type=int)
    parser.add_argument("--num-workers", default=4, type=int)
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()

    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the upstream AeSPa benchmark")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Expose exactly one physical GPU with CUDA_VISIBLE_DEVICES; "
            f"found {torch.cuda.device_count()} visible GPUs"
        )

    seed = 2027
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    cfg = OmegaConf.load(args.config)
    cfg.hyper_params.gpu = "0"
    output_root = Path(args.output_root or cfg.paths.save_folder).resolve()
    shard_dir = output_root / f"shard_{args.shard_index:02d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.save_folder = str(shard_dir)

    dataset = MRIDataset(
        root=cfg.files.data_path,
        target_size=int(cfg.files.target_size),
        which_data=str(cfg.files.which_data),
        data_norm_type=str(cfg.files.data_norm_type),
    )
    indices = list(range(args.shard_index, len(dataset), args.num_shards))
    csv_path = shard_dir / "eval_metrics.csv"
    completed = read_completed(csv_path)
    invalid_completed = completed - set(indices)
    if invalid_completed:
        raise RuntimeError(
            "Existing CSV was created with a different shard layout; "
            f"unexpected indices={sorted(invalid_completed)[:20]}"
        )
    pending = [index for index in indices if index not in completed]

    print(f"Dataset slices : {len(dataset)}")
    print(f"Shard          : {args.shard_index}/{args.num_shards}")
    print(f"Assigned       : {len(indices)}")
    print(f"Completed      : {len(completed)}")
    print(f"Pending        : {len(pending)}")
    print(f"Output         : {shard_dir}")

    if not csv_path.exists():
        with csv_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(HEADER)

    loader = DataLoader(
        Subset(dataset, pending),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
    )
    device = torch.device("cuda:0")
    loop = tqdm(
        zip(pending, loader),
        total=len(pending),
        desc=f"Shard {args.shard_index}",
        unit="slice",
    )
    for global_index, batch in loop:
        values = reconstruct_step(cfg, batch, device, global_index)
        psnr2d, ssim2d, psnr3d, ssim3d, nmse, _ = values
        with csv_path.open("a", newline="") as handle:
            csv.writer(handle).writerow(
                [global_index, psnr2d, ssim2d, psnr3d, ssim3d, nmse]
            )
            handle.flush()
            os.fsync(handle.fileno())

    print(f"Shard complete: {csv_path}")


if __name__ == "__main__":
    main()

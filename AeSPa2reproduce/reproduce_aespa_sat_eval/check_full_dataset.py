"""Validate the upstream full-dataset input without running reconstruction."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from mridataset import MRIDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/AeSPa.yaml")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    data_path = Path(cfg.files.data_path).expanduser().resolve()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_path}")

    h5_files = sorted(data_path.rglob("*.h5"))
    if not h5_files:
        raise RuntimeError(f"No H5 files found under: {data_path}")

    dataset = MRIDataset(
        root=data_path,
        target_size=int(cfg.files.target_size),
        which_data=str(cfg.files.which_data),
        data_norm_type=str(cfg.files.data_norm_type),
    )
    if len(dataset) == 0:
        raise RuntimeError("The upstream MRIDataset contains zero slices")

    sample = dataset[0]
    print("Full-dataset check passed")
    print(f"Data path       : {data_path}")
    print(f"H5 volumes      : {len(h5_files)}")
    print(f"Total slices    : {len(dataset)}")
    print(f"First file      : {sample['fname']}")
    print(f"First k-space   : {tuple(sample['kspace'].shape)}")
    print(f"First target    : {tuple(sample['rss'].shape)}")
    print(f"First shape_raw : {tuple(sample['shape_raw'])}")
    print(f"Target size     : {cfg.files.target_size}")
    print(f"Normalization   : {cfg.files.data_norm_type}")
    print(f"Mask            : {cfg.params.mask}")


if __name__ == "__main__":
    main()

"""Resume a shard using SAT's actual FastMRIMC data and SAT metrics.

Only the reconstruction engine changes: the senior AeSPa model or SAT's
integrated AeSPa adapter. Neither mode uses the copy's MRIDataset for input.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from check_sat_data_alignment import check_config, check_dataset, check_mask, compare_with_sat
from compare_sat_slice_metrics import HEADER, METRICS
from sat_model_ops import detect_sat_bridge_protocol
from sat_senior_input import make_senior_batch
from util_eval import center_crop


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_for(args, total_slices):
    here = Path(__file__).resolve().parent
    sat = args.sat_root.resolve()
    files = {
        "aespa_config": args.config.resolve(),
        "sat_config": args.sat_config.resolve(),
        "sat_dataset": sat / "sat/datasets/fastmrimc.py",
        "sat_common": sat / "sat/datasets/common.py",
        "sat_model": sat / "sat/models/aespa.py",
        "sat_bridge": sat / "sat/models/aespa_bridge.py",
        "sat_metrics": sat / "sat/utils/util_metric.py",
        "senior_reconstruction": here / "reconv1.py",
        "senior_model": here / "model.py",
        "senior_mr_utils": here / "mr_utils.py",
        "senior_utils": here / "utils.py",
        "senior_metric_adapter": here / "sat_metric_eval.py",
        "senior_input_adapter": here / "sat_senior_input.py",
        "runner": here / "run_strict_sat_shard.py",
    }
    return {
        "schema": 1,
        "engine": args.engine,
        "data_protocol": "sat_fastmrimc",
        "model_protocol": "upstream",
        "total_slices": total_slices,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "files_sha256": {key: sha256(path) for key, path in files.items()},
    }


def prepare_shard(shard_dir, manifest, identities):
    manifest_path = shard_dir / "run_manifest.json"
    csv_path = shard_dir / "slice_metrics.csv"
    if shard_dir.exists():
        if not manifest_path.is_file():
            raise RuntimeError(f"Existing shard has no manifest; use a new output root: {shard_dir}")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise RuntimeError(f"Shard config/code changed; do not resume into {shard_dir}")
    else:
        shard_dir.mkdir(parents=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (shard_dir / "model_protocol.txt").write_text("upstream\n", encoding="utf-8")
        (shard_dir / "data_protocol.txt").write_text("sat_fastmrimc\n", encoding="utf-8")

    if not csv_path.exists():
        with csv_path.open("w", newline="") as handle:
            csv.writer(handle).writerow(HEADER)
    completed = set()
    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            raise RuntimeError(f"Unexpected CSV header: {csv_path}")
        for row in reader:
            if None in row or None in row.values() or not all(row.values()):
                raise RuntimeError(f"Incomplete CSV row in {csv_path}; inspect before resuming")
            index = int(row["slice_idx"])
            if index in completed or index not in identities:
                raise RuntimeError(f"Duplicate or out-of-shard slice {index} in {csv_path}")
            if (row["volume_id"], int(row["slice_in_volume"])) != identities[index]:
                raise RuntimeError(f"SAT slice identity changed for index {index} in {csv_path}")
            if not all(np.isfinite(float(row[key])) for key in METRICS):
                raise RuntimeError(f"Non-finite metrics for slice {index} in {csv_path}")
            completed.add(index)
    return csv_path, completed


def sat_metrics(model, metric_module, sat_dataset, ifft2c_pt, index, device):
    x, full_kspace, mask_cat, max_value, shape_raw = sat_dataset[index]
    with torch.no_grad():
        full_batch = full_kspace.unsqueeze(0).to(device)
        coil_image = torch.view_as_complex(ifft2c_pt(full_batch).contiguous())
        target = torch.sqrt(torch.sum(torch.abs(coil_image) ** 2, dim=1)).unsqueeze(1)
        prediction = model(x.unsqueeze(0).to(device), mask_cat.unsqueeze(0).to(device))
    crop_shape = shape_raw.cpu().numpy()
    gt = center_crop(target[0].cpu().numpy(), crop_shape)
    pred = center_crop(prediction[0].cpu().numpy(), crop_shape)
    if gt.shape != pred.shape:
        raise RuntimeError(f"SAT target/prediction shapes differ: {gt.shape}, {pred.shape}")
    maxval = max_value.item()
    return (
        metric_module.mae(gt, pred),
        metric_module.mse(gt, pred),
        metric_module.nmse(gt, pred),
        metric_module.psnr(gt, pred, maxval),
        metric_module.ssim(gt, pred, maxval),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("senior", "sat"), required=True)
    parser.add_argument("--config", type=Path, default=Path("conf/AeSPa_fastmri_knee.yaml"))
    parser.add_argument("--sat-root", type=Path, required=True)
    parser.add_argument("--sat-config", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-slices", type=int, help="Pilot: at most this many pending slices")
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Invalid shard index/count")
    if args.max_slices is not None and args.max_slices < 1:
        parser.error("--max-slices must be positive")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU per process with CUDA_VISIBLE_DEVICES")
    bridge_path = args.sat_root / "sat/models/aespa_bridge.py"
    if detect_sat_bridge_protocol(bridge_path) != "upstream":
        raise RuntimeError("SAT bridge must use the senior-aligned upstream model operations")

    cfg = OmegaConf.load(args.config)
    check_config(cfg)
    check_mask()
    original_dataset = check_dataset(cfg)
    sat_dataset, ifft2c_pt = compare_with_sat(
        original_dataset, cfg, args.sat_root, args.sat_config
    )
    if args.output_root.resolve() == Path(cfg.paths.save_folder).resolve():
        raise ValueError("Do not overwrite the original senior output")
    identities = {
        index: (Path(sat_dataset.slicedata.raw_samples[index][0]).stem,
                sat_dataset.slicedata.raw_samples[index][1])
        for index in range(args.shard_index, len(sat_dataset), args.num_shards)
    }
    assigned = set(identities)
    shard_dir = args.output_root.resolve() / f"shard_{args.shard_index:02d}"
    csv_path, completed = prepare_shard(
        shard_dir, manifest_for(args, len(sat_dataset)), identities
    )
    pending = sorted(assigned - completed)
    if args.max_slices is not None:
        pending = pending[:args.max_slices]
    print(
        f"Engine={args.engine} SAT slices={len(sat_dataset)} "
        f"shard={args.shard_index}/{args.num_shards} assigned={len(assigned)} "
        f"completed={len(completed)} pending={len(pending)} output={csv_path}",
        flush=True,
    )
    if not pending:
        return

    device = torch.device("cuda:0")
    if args.engine == "senior":
        # Keep the designated senior model path; only adapt SAT data and metrics.
        from reconv1 import reconstruct_step
        cfg.hyper_params.gpu = "0"
        cfg.paths.save_folder = str(shard_dir)
    else:
        sat_cfg = OmegaConf.load(args.sat_config)
        model_module = load_module("_sat_aespa_strict_shard", args.sat_root / "sat/models/aespa.py")
        metric_module = load_module("_sat_metric_strict_shard", args.sat_root / "sat/utils/util_metric.py")
        model = model_module.AeSPaRecon(sat_cfg).eval()

    for index in pending:
        fname, slice_in_volume, _ = sat_dataset.slicedata.raw_samples[index]
        volume_id = Path(fname).stem
        if args.engine == "senior":
            batch, mask_2d, _, batch_volume, batch_slice = make_senior_batch(
                sat_dataset, index, ifft2c_pt, device
            )
            if (batch_volume, batch_slice) != (volume_id, slice_in_volume):
                raise RuntimeError(f"SAT identity changed at slice {index}")
            values = reconstruct_step(
                cfg, batch, device, index, eval_protocol="sat",
                model_protocol="upstream", mask_override=mask_2d,
            )[:5]
        else:
            # The unsharded SAT test would label this call by its global index.
            model.slices_finished = index
            values = sat_metrics(model, metric_module, sat_dataset, ifft2c_pt, index, device)
        if not all(np.isfinite(float(value)) for value in values):
            raise RuntimeError(f"Non-finite metrics for slice {index}")
        with csv_path.open("a", newline="") as handle:
            csv.writer(handle).writerow([index, volume_id, slice_in_volume, *values])
            handle.flush()
            os.fsync(handle.fileno())
        print(f"Completed slice {index}: PSNR={values[3]:.5f} SSIM={values[4]:.5f}", flush=True)
    print(f"Run complete: {csv_path}", flush=True)


if __name__ == "__main__":
    main()

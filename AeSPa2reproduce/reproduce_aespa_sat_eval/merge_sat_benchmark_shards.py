"""Merge SAT-protocol metrics from non-overlapping original-AeSPa shards."""

import argparse
import csv
from pathlib import Path

import numpy as np


HEADER = ["slice_idx", "volume_id", "slice_in_volume", "MAE", "MSE", "NMSE", "PSNR", "SSIM"]
METRICS = HEADER[3:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--num-shards", default=4, type=int)
    parser.add_argument("--expected-slices", required=True, type=int)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    rows = {}
    protocols = set()
    for shard_index in range(args.num_shards):
        shard_dir = output_root / f"shard_{shard_index:02d}"
        protocol_path = shard_dir / "model_protocol.txt"
        protocols.add(
            protocol_path.read_text(encoding="utf-8").strip()
            if protocol_path.exists() else "upstream"
        )
        csv_path = shard_dir / "slice_metrics.csv"
        with csv_path.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != HEADER:
                raise RuntimeError(f"Unexpected CSV header in {csv_path}: {reader.fieldnames}")
            for row in reader:
                index = int(row["slice_idx"])
                if index in rows:
                    raise RuntimeError(f"Duplicate slice index: {index}")
                rows[index] = row

    if len(protocols) != 1:
        raise RuntimeError(f"Shards use different model protocols: {sorted(protocols)}")

    expected = set(range(args.expected_slices))
    if set(rows) != expected:
        raise RuntimeError(
            f"Incomplete shards: missing={sorted(expected - set(rows))[:20]}, "
            f"extra={sorted(set(rows) - expected)[:20]}"
        )

    values = np.asarray(
        [[float(rows[index][name]) for name in METRICS] for index in sorted(rows)],
        dtype=np.float64,
    )
    means = values.mean(axis=0)
    stds = values.std(axis=0)
    merged_path = output_root / "slice_metrics.csv"
    with merged_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for index in sorted(rows):
            writer.writerow([rows[index][name] for name in HEADER])

    summary_path = output_root / "summary_metrics.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["statistic", *METRICS])
        writer.writerow(["Average", *means])
        writer.writerow(["Std", *stds])

    for name, mean, std in zip(METRICS, means, stds):
        print(f"{name}: {mean:.5f} +/- {std:.5f}")
    print(f"Model protocol: {next(iter(protocols))}")
    print(f"Merged slice metrics: {merged_path}")
    print(f"Summary metrics: {summary_path}")


if __name__ == "__main__":
    main()

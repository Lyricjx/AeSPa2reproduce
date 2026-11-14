"""Merge shard CSVs and reproduce the upstream mean/std aggregation."""

import argparse
import csv
from pathlib import Path

import numpy as np


HEADER = ["Slice", "PSNR2d", "SSIM2d", "PSNR3d", "SSIM3d", "NMSE"]
METRIC_COLUMNS = HEADER[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--num-shards", default=4, type=int)
    parser.add_argument("--expected-slices", required=True, type=int)
    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    rows = {}
    for shard_index in range(args.num_shards):
        csv_path = output_root / f"shard_{shard_index:02d}" / "eval_metrics.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing shard CSV: {csv_path}")
        with csv_path.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != HEADER:
                raise RuntimeError(
                    f"Unexpected CSV header in {csv_path}: {reader.fieldnames}"
                )
            for row in reader:
                index = int(row["Slice"])
                if index in rows:
                    raise RuntimeError(f"Duplicate slice index: {index}")
                rows[index] = [float(row[name]) for name in METRIC_COLUMNS]

    expected = set(range(args.expected_slices))
    actual = set(rows)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(
            f"Incomplete shard results: missing={missing[:20]}, extra={extra[:20]}"
        )

    ordered = [(index, rows[index]) for index in sorted(rows)]
    values = np.asarray([metrics for _, metrics in ordered], dtype=np.float64)
    means = np.mean(values, axis=0)
    stds = np.std(values, axis=0)

    merged_path = output_root / "eval_metrics.csv"
    with merged_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for index, metrics in ordered:
            writer.writerow([index, *metrics])
        writer.writerow([])
        writer.writerow(["Average", *means])
        writer.writerow(["Std", *stds])

    print_order = [4, 0, 1, 2, 3]
    for column_index in print_order:
        print(
            f"{METRIC_COLUMNS[column_index]}: "
            f"{means[column_index]:.5f} +/- {stds[column_index]:.5f}"
        )
    print(f"Merged metrics saved to: {merged_path}")


if __name__ == "__main__":
    main()

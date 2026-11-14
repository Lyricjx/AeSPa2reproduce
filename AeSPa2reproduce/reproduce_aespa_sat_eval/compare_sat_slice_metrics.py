"""Compare paired slice metrics from AeSPa and the integrated SAT benchmark."""

import argparse
import csv
from pathlib import Path

import numpy as np


HEADER = ["slice_idx", "volume_id", "slice_in_volume", "MAE", "MSE", "NMSE", "PSNR", "SSIM"]
METRICS = HEADER[3:]


def load_rows(path):
    rows = {}
    with Path(path).open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != HEADER:
            raise ValueError(f"Unexpected CSV header in {path}: {reader.fieldnames}")
        for row in reader:
            index = int(row["slice_idx"])
            if index in rows:
                raise ValueError(f"Duplicate slice {index} in {path}")
            rows[index] = row
    return rows


def compare(reference_path, candidate_path):
    reference = load_rows(reference_path)
    candidate = load_rows(candidate_path)
    paired = sorted(reference.keys() & candidate.keys())
    if not paired:
        raise ValueError("The two CSV files have no common slice indices")
    for index in paired:
        identity = ("volume_id", "slice_in_volume")
        if any(reference[index][key] != candidate[index][key] for key in identity):
            raise ValueError(f"Slice identity differs at index {index}")

    print(f"Paired slices: {len(paired)}; reference: {len(reference)}; candidate: {len(candidate)}")
    print(f"Unpaired reference/candidate: {len(reference) - len(paired)}/{len(candidate) - len(paired)}")
    for metric in METRICS:
        delta = np.array([
            float(candidate[index][metric]) - float(reference[index][metric])
            for index in paired
        ])
        if not np.isfinite(delta).all():
            raise ValueError(f"Non-finite {metric} difference")
        worst = paired[int(np.argmax(np.abs(delta)))]
        print(
            f"{metric}: mean_delta={delta.mean():+.6g}, "
            f"max_abs_delta={np.max(np.abs(delta)):.6g} at slice {worst}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Integrated SAT slice_metrics.csv")
    parser.add_argument("--candidate", required=True, help="AeSPa SAT-eval slice_metrics.csv")
    args = parser.parse_args()
    compare(args.reference, args.candidate)


if __name__ == "__main__":
    main()

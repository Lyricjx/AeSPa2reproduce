"""Merge complete strict-SAT shards without mixing configs or data protocols."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_sat_slice_metrics import HEADER, METRICS


def load_shards(output_root, num_shards, expected_slices):
    rows = {}
    baseline = None
    for shard_index in range(num_shards):
        shard_dir = output_root / f"shard_{shard_index:02d}"
        manifest = json.loads((shard_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != 1 or manifest.get("data_protocol") != "sat_fastmrimc":
            raise RuntimeError(f"Not a strict SAT-data shard: {shard_dir}")
        if manifest.get("model_protocol") != "upstream":
            raise RuntimeError(f"Not a senior-aligned model shard: {shard_dir}")
        if manifest.get("shard_index") != shard_index:
            raise RuntimeError(f"Wrong shard index in {shard_dir}")
        if manifest.get("num_shards") != num_shards or manifest.get("total_slices") != expected_slices:
            raise RuntimeError(f"Shard layout differs in {shard_dir}")
        common = {key: value for key, value in manifest.items() if key != "shard_index"}
        if baseline is None:
            baseline = common
        elif common != baseline:
            raise RuntimeError(f"Mixed engine, config or code versions across shards: {shard_dir}")
        for name, expected in (("model_protocol.txt", "upstream"), ("data_protocol.txt", "sat_fastmrimc")):
            if (shard_dir / name).read_text(encoding="utf-8").strip() != expected:
                raise RuntimeError(f"Protocol marker mismatch: {shard_dir / name}")
        csv_path = shard_dir / "slice_metrics.csv"
        with csv_path.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != HEADER:
                raise RuntimeError(f"Unexpected CSV header: {csv_path}")
            for row in reader:
                if None in row or None in row.values() or not all(row.values()):
                    raise RuntimeError(f"Incomplete CSV row: {csv_path}")
                index = int(row["slice_idx"])
                if index in rows or index < 0 or index >= expected_slices:
                    raise RuntimeError(f"Duplicate or out-of-range slice {index}")
                if index % num_shards != shard_index:
                    raise RuntimeError(f"Slice {index} belongs to another shard")
                if not all(np.isfinite(float(row[key])) for key in METRICS):
                    raise RuntimeError(f"Non-finite metrics for slice {index}")
                rows[index] = row
    expected = set(range(expected_slices))
    if set(rows) != expected:
        raise RuntimeError(f"Incomplete shards: missing={sorted(expected - set(rows))[:20]}")
    return rows, baseline


def write_metrics(output_root, rows, manifest):
    for name in ("slice_metrics.csv", "summary_metrics.csv", "volume_metrics.csv", "run_manifest.json"):
        if (output_root / name).exists():
            raise FileExistsError(f"Merged output already exists: {output_root / name}")
    indices = sorted(rows)
    values = np.asarray([[float(rows[index][key]) for key in METRICS] for index in indices])
    with (output_root / "slice_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for index in indices:
            writer.writerow([rows[index][key] for key in HEADER])
    with (output_root / "summary_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["statistic", *METRICS])
        writer.writerow(["Average", *values.mean(axis=0)])
        writer.writerow(["Std", *values.std(axis=0)])
    volumes = sorted({rows[index]["volume_id"] for index in indices})
    with (output_root / "volume_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["volume_id", "n_slices", *METRICS])
        for volume in volumes:
            selected = [index for index in indices if rows[index]["volume_id"] == volume]
            per_volume = np.asarray([[float(rows[index][key]) for key in METRICS] for index in selected])
            writer.writerow([volume, len(selected), *per_volume.mean(axis=0)])
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return values.mean(axis=0), values.std(axis=0), len(volumes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--num-shards", default=4, type=int)
    parser.add_argument("--expected-slices", required=True, type=int)
    args = parser.parse_args()
    if args.num_shards < 1 or args.expected_slices < 1:
        parser.error("Shard and slice counts must be positive")
    root = args.output_root.resolve()
    rows, manifest = load_shards(root, args.num_shards, args.expected_slices)
    means, stds, num_volumes = write_metrics(root, rows, manifest)
    print(f"Engine={manifest['engine']} slices={len(rows)} volumes={num_volumes}")
    for name, mean, std in zip(METRICS, means, stds):
        print(f"{name}: {mean:.5f} +/- {std:.5f}")
    print(f"Merged strict SAT-data metrics: {root / 'slice_metrics.csv'}")


if __name__ == "__main__":
    main()

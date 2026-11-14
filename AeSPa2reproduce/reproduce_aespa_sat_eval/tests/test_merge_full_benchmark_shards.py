"""Standalone smoke test for exact coverage and upstream-style aggregation."""

import csv
from pathlib import Path
import subprocess
import sys
import shutil

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HEADER = ["Slice", "PSNR2d", "SSIM2d", "PSNR3d", "SSIM3d", "NMSE"]


def main():
    output_root = ROOT / ".merge_test_tmp"
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir()
    try:
        expected_rows = []
        for shard_index in range(4):
            shard_dir = output_root / f"shard_{shard_index:02d}"
            shard_dir.mkdir()
            with (shard_dir / "eval_metrics.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                for index in range(shard_index, 8, 4):
                    metrics = [
                        30.0 + index,
                        0.8 + index * 0.01,
                        31.0 + index,
                        0.7 + index * 0.01,
                        0.01 + index * 0.001,
                    ]
                    writer.writerow([index, *metrics])
                    expected_rows.append((index, metrics))

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "merge_full_benchmark_shards.py"),
                "--output-root",
                str(output_root),
                "--num-shards",
                "4",
                "--expected-slices",
                "8",
            ],
            check=True,
        )

        with (output_root / "eval_metrics.csv").open("r", newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows[0] == HEADER
        assert [int(row[0]) for row in rows[1:9]] == list(range(8))

        ordered = np.asarray(
            [metrics for _, metrics in sorted(expected_rows)], dtype=np.float64
        )
        average_row = rows[10]
        std_row = rows[11]
        assert average_row[0] == "Average"
        assert std_row[0] == "Std"
        np.testing.assert_allclose(
            np.asarray(average_row[1:], dtype=float), np.mean(ordered, axis=0)
        )
        np.testing.assert_allclose(
            np.asarray(std_row[1:], dtype=float), np.std(ordered, axis=0)
        )
    finally:
        if output_root.exists():
            shutil.rmtree(output_root)

    print("Shard merge smoke test passed")


if __name__ == "__main__":
    main()

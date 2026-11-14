"""CPU test for complete, metadata-preserving SAT shard aggregation."""

import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HEADER = ["slice_idx", "volume_id", "slice_in_volume", "MAE", "MSE", "NMSE", "PSNR", "SSIM"]


class SatShardMergeTest(unittest.TestCase):
    def test_rejects_mixed_model_protocols(self):
        with TemporaryDirectory(prefix=".sat_merge_test_", dir=ROOT / "tests") as temporary:
            output_root = Path(temporary)
            for shard_index, protocol in enumerate(("upstream", "sat")):
                shard_dir = output_root / f"shard_{shard_index:02d}"
                shard_dir.mkdir()
                (shard_dir / "model_protocol.txt").write_text(protocol + "\n")
                with (shard_dir / "slice_metrics.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(HEADER)
                    writer.writerow([
                        shard_index, "volume_0", shard_index,
                        0.1, 0.01, 0.1, 30.0, 0.8,
                    ])
            result = subprocess.run([
                sys.executable, str(ROOT / "merge_sat_benchmark_shards.py"),
                "--output-root", str(output_root),
                "--num-shards", "2", "--expected-slices", "2",
            ], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("different model protocols", result.stderr)

    def test_merge(self):
        with TemporaryDirectory(prefix=".sat_merge_test_", dir=ROOT / "tests") as temporary:
            output_root = Path(temporary)
            for shard_index in range(2):
                shard_dir = output_root / f"shard_{shard_index:02d}"
                shard_dir.mkdir()
                with (shard_dir / "slice_metrics.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(HEADER)
                    for index in range(shard_index, 4, 2):
                        writer.writerow([
                            index, f"volume_{index // 2}", index % 2,
                            index + 0.1, index + 0.2, index + 0.3,
                            index + 30.0, index + 0.4,
                        ])

            subprocess.run([
                sys.executable, str(ROOT / "merge_sat_benchmark_shards.py"),
                "--output-root", str(output_root),
                "--num-shards", "2", "--expected-slices", "4",
            ], check=True, capture_output=True, text=True)

            with (output_root / "slice_metrics.csv").open("r", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["slice_idx"]) for row in rows], list(range(4)))
            self.assertEqual(rows[2]["volume_id"], "volume_1")

            with (output_root / "summary_metrics.csv").open("r", newline="") as handle:
                summary = list(csv.DictReader(handle))
            expected = np.arange(4, dtype=np.float64) + 0.3
            self.assertAlmostEqual(float(summary[0]["NMSE"]), expected.mean())
            self.assertAlmostEqual(float(summary[1]["NMSE"]), expected.std())


if __name__ == "__main__":
    unittest.main()

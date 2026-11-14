"""CPU checks for strict SAT-data shard identity and aggregation."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_sat_slice_metrics import HEADER
from merge_strict_sat_shards import load_shards, write_metrics

TEST_DIR = Path(__file__).resolve().parent


class StrictSatMergeTest(unittest.TestCase):
    def make_shards(self, root):
        for shard_index in range(2):
            shard = root / f"shard_{shard_index:02d}"
            shard.mkdir()
            manifest = {
                "schema": 1, "engine": "senior", "data_protocol": "sat_fastmrimc",
                "model_protocol": "upstream", "total_slices": 4,
                "num_shards": 2, "shard_index": shard_index,
                "files_sha256": {"runner": "same"},
            }
            (shard / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (shard / "model_protocol.txt").write_text("upstream\n", encoding="utf-8")
            (shard / "data_protocol.txt").write_text("sat_fastmrimc\n", encoding="utf-8")
            with (shard / "slice_metrics.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(HEADER)
                for index in range(shard_index, 4, 2):
                    writer.writerow([index, f"volume_{index // 2}", index % 2,
                                     0.1, 0.01, 0.02, 30.0 + index, 0.8])

    def test_merge_complete_and_volume_means(self):
        with TemporaryDirectory(prefix=".strict_merge_", dir=TEST_DIR) as temporary:
            root = Path(temporary)
            self.make_shards(root)
            rows, manifest = load_shards(root, 2, 4)
            means, _, volumes = write_metrics(root, rows, manifest)
            self.assertEqual(volumes, 2)
            self.assertAlmostEqual(means[3], 31.5)
            with (root / "volume_metrics.csv").open(newline="") as handle:
                per_volume = list(csv.DictReader(handle))
            self.assertEqual([float(row["PSNR"]) for row in per_volume], [30.5, 32.5])
            with self.assertRaises(FileExistsError):
                write_metrics(root, rows, manifest)

    def test_rejects_missing_or_mixed_shards(self):
        with TemporaryDirectory(prefix=".strict_merge_", dir=TEST_DIR) as temporary:
            root = Path(temporary)
            self.make_shards(root)
            csv_path = root / "shard_01/slice_metrics.csv"
            lines = csv_path.read_text().splitlines()
            csv_path.write_text("\n".join(lines[:-1]) + "\n")
            with self.assertRaisesRegex(RuntimeError, "Incomplete shards"):
                load_shards(root, 2, 4)
            csv_path.write_text("\n".join(lines) + "\n")
            manifest_path = root / "shard_01/run_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files_sha256"]["runner"] = "changed"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError, "Mixed engine, config or code"):
                load_shards(root, 2, 4)

    def test_rejects_wrong_shard_assignment(self):
        with TemporaryDirectory(prefix=".strict_merge_", dir=TEST_DIR) as temporary:
            root = Path(temporary)
            self.make_shards(root)
            csv_path = root / "shard_00/slice_metrics.csv"
            contents = csv_path.read_text().replace("2,volume_1,0", "3,volume_1,0")
            csv_path.write_text(contents)
            with self.assertRaisesRegex(RuntimeError, "belongs to another shard"):
                load_shards(root, 2, 4)


if __name__ == "__main__":
    unittest.main()

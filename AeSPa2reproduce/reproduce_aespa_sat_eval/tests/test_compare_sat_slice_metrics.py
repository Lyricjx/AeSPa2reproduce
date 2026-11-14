"""CPU checks for identity-safe paired metric comparison."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compare_sat_slice_metrics import HEADER, compare


class CompareSatSliceMetricsTest(unittest.TestCase):
    def test_compare_requires_same_slice_identity(self):
        with TemporaryDirectory() as temporary:
            reference = Path(temporary) / "reference.csv"
            candidate = Path(temporary) / "candidate.csv"
            for path, volume in ((reference, "file1"), (candidate, "file2")):
                with path.open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(HEADER)
                    writer.writerow([0, volume, 0, 0.1, 0.01, 0.1, 30.0, 0.8])
            with self.assertRaisesRegex(ValueError, "identity differs"):
                compare(reference, candidate)


if __name__ == "__main__":
    unittest.main()

"""Tests for adapting SAT tensors without changing the senior model."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from sat_senior_input import make_senior_batch


class FakeDataset:
    def __init__(self, x, full_kspace, mask_cat):
        self.item = (
            x, full_kspace, mask_cat, torch.tensor(1.0), torch.tensor([4, 4]),
        )
        self.slicedata = SimpleNamespace(
            raw_samples=[("/data/file1000528.h5", 0, {})]
        )

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.item


class SatSeniorInputTest(unittest.TestCase):
    def test_preserves_sat_model_input_mask_and_target(self):
        full = torch.arange(2 * 4 * 4 * 2, dtype=torch.float64).reshape(2, 4, 4, 2)
        mask_cat = torch.zeros(2, 1, 4, 1)
        mask_cat[0, 0, 1::2, 0] = 1
        x = full * mask_cat[0]
        dataset = FakeDataset(x, full, mask_cat)

        batch, mask, target, volume_id, slice_number = make_senior_batch(
            dataset, 0, lambda tensor: tensor, torch.device("cpu")
        )

        np.testing.assert_array_equal(mask, np.tile([0, 1, 0, 1], (4, 1)))
        self.assertEqual(batch["kspace"].dtype, torch.complex64)
        self.assertEqual(batch["rss"].dtype, torch.float64)
        self.assertEqual(batch["kspace"].shape, (1, 2, 4, 4))
        np.testing.assert_array_equal(target, batch["rss"][0].numpy())
        self.assertEqual((volume_id, slice_number), ("file1000528", 0))

    def test_rejects_a_different_zero_filled_input(self):
        full = torch.zeros(2, 4, 4, 2)
        mask_cat = torch.ones(2, 1, 4, 1)
        x = full.clone()
        x[0, 0, 0, 0] = 1
        dataset = FakeDataset(x, full, mask_cat)

        with self.assertRaises(AssertionError):
            make_senior_batch(dataset, 0, lambda tensor: tensor, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()

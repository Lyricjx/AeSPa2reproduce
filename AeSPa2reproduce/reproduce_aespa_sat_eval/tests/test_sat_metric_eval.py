"""CPU smoke test for SAT scaling, cropping, and unrenormalized metrics."""

import numpy as np
import unittest

from sat_metric_eval import evaluate_sat, prepare_sat_images
from util_eval import center_crop, mae, mse, nmse, psnr, ssim


class SatMetricEvaluationTest(unittest.TestCase):
    def test_sat_evaluation(self):
        target = np.linspace(0.02, 0.2, 12 * 12, dtype=np.float32).reshape(12, 12)
        input_scale = 0.05
        scale = np.float32(input_scale) * np.float32(12)
        final_image = (target * np.float32(0.9) / scale).astype(np.complex64)
        shape_raw = np.asarray([10, 8])

        actual = evaluate_sat(target, final_image, shape_raw, 1.0, input_scale)
        gt = center_crop(target, shape_raw)
        pred = center_crop(np.abs(final_image) * scale, shape_raw)
        saved_gt, saved_pred = prepare_sat_images(
            target, final_image, shape_raw, 1.0, input_scale
        )
        np.testing.assert_array_equal(saved_gt, gt)
        np.testing.assert_allclose(saved_pred, pred, rtol=1e-6)
        expected = (
            mae(gt, pred), mse(gt, pred), nmse(gt, pred),
            psnr(gt, pred, 1.0), ssim(gt, pred, 1.0),
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
        self.assertGreater(actual[2], 0.009)


if __name__ == "__main__":
    unittest.main()

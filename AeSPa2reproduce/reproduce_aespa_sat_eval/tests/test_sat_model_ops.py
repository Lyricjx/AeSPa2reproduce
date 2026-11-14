"""CPU checks for the three SAT-bridge-specific AeSPa operations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from sat_model_ops import (
    aksm_tv_input, coil_combine, detect_sat_bridge_protocol, initial_image,
)


def tv(image):
    height, width = image.shape
    return (
        torch.abs(image[1:] - image[:-1]).sum()
        + torch.abs(image[:, 1:] - image[:, :-1]).sum()
    ) / (height * width)


class SatModelOpsTest(unittest.TestCase):
    def test_detects_bridge_modes(self):
        source = (
            "def _coil_combine(image, cmap):\n"
            "    return {combine}\n"
            "def reconstruct():\n"
            "    initial = {initial}\n"
            "    aksm_loss = _tv_image({tv_input})\n"
        )
        with TemporaryDirectory() as temporary:
            bridge = Path(temporary) / "aespa_bridge.py"
            for mode, combine, initial, tv_input in (
                ("sat", "torch.polar(magnitude, phase)",
                 "torch.polar(zf_rss, zf_phase)", "torch.abs(attended_image)"),
                ("upstream", "torch.complex(real, imag)",
                 "torch.complex(real, imag)", "attended_image"),
            ):
                bridge.write_text(source.format(
                    combine=combine, initial=initial, tv_input=tv_input,
                ), encoding="utf-8")
                self.assertEqual(detect_sat_bridge_protocol(bridge), mode)

    def test_initial_image_matches_polar(self):
        magnitude = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        phase = torch.tensor([[0.0, 0.5], [1.0, -0.5]])
        torch.testing.assert_close(initial_image(magnitude, phase), torch.polar(magnitude, phase))

    def test_coil_combine_matches_bridge_formula(self):
        image = torch.tensor([[[1 + 1j, 2 + 0j], [1 - 1j, 2 + 2j]]])
        cmap = torch.ones_like(image)
        magnitude = torch.sqrt(torch.sum(torch.abs(image) ** 2, dim=0))
        phase = torch.angle(torch.sum(image * torch.conj(cmap), dim=0))
        torch.testing.assert_close(coil_combine(image, cmap), torch.polar(magnitude, phase))

    def test_aksm_tv_ignores_phase_and_backpropagates(self):
        image = torch.tensor(
            [[1 + 0j, -1 + 0j], [1 + 0j, -1 + 0j]],
            dtype=torch.complex64, requires_grad=True,
        )
        sat_loss = tv(aksm_tv_input(image))
        senior_loss = tv(image)
        self.assertEqual(sat_loss.item(), 0.0)
        self.assertGreater(senior_loss.item(), 0.0)
        (sat_loss + senior_loss).backward()
        self.assertTrue(torch.isfinite(image.grad).all())


if __name__ == "__main__":
    unittest.main()

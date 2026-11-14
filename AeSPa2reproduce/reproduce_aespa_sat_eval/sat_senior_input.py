"""Adapt one SAT dataset item to the senior AeSPa model's batch format."""

from pathlib import Path

import torch


def make_senior_batch(sat_dataset, index, ifft2c_pt, device):
    """Keep SAT's full k-space/target/mask; adapt only the model call format."""
    x, full_kspace, mask_cat, max_value, shape_raw = sat_dataset[index]
    if full_kspace.ndim != 4 or full_kspace.shape[-1] != 2:
        raise ValueError("SAT full k-space must be [coils, height, width, 2]")
    height, width = full_kspace.shape[1:3]
    if mask_cat.ndim != 4 or mask_cat.shape[0] < 1 or mask_cat.shape[-1] != 1:
        raise ValueError("SAT mask_cat must have a leading acquisition channel")
    mask_2d = mask_cat[0, ..., 0].expand(height, width).cpu().numpy()

    # SAT's AeSPa adapter casts zfkspace to float32 before its model receives it.
    model_kspace = torch.view_as_complex(full_kspace.to(torch.float32).contiguous())
    sat_model_input = torch.view_as_complex(x.to(torch.float32).contiguous())
    expected_input = model_kspace * torch.from_numpy(mask_2d)
    torch.testing.assert_close(sat_model_input, expected_input, rtol=0, atol=0)

    # Same GPU RSS target as SAT util_bench and run_sat_reference_slice.py.
    with torch.no_grad():
        full_batch = full_kspace.unsqueeze(0).to(device)
        coil_image = torch.view_as_complex(ifft2c_pt(full_batch).contiguous())
        target = torch.sqrt(torch.sum(torch.abs(coil_image) ** 2, dim=1))
    fname, slice_in_volume, _ = sat_dataset.slicedata.raw_samples[index]
    batch = {
        "fname": [Path(fname).name],
        "kspace": model_kspace.unsqueeze(0),
        "rss": target.cpu(),
        "max_val": max_value.reshape(1),
        "shape_raw": shape_raw.reshape(1, 2),
    }
    return batch, mask_2d, target[0].cpu().numpy(), Path(fname).stem, slice_in_volume

"""Read-only preflight for the SAT knee configuration used in this comparison."""

import argparse
import importlib
from pathlib import Path
import sys
from types import ModuleType

import h5py
import numpy as np
import torch
from fastmri.data.subsample import create_mask_for_mask_type
from omegaconf import OmegaConf

from mridataset import MRIDataset
from mr_utils import get_mask
from sat_model_ops import detect_sat_bridge_protocol


def check_config(cfg):
    expected = {
        "files.which_data": "knee",
        "files.target_size": 320,
        "files.data_norm_type": "volume_max",
        "params.mask": "equispaced1d",
        "params.reduction_factor": 4,
        "params.center_fraction": 0.08,
        "params.acs": 25,
    }
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        if actual != value:
            raise ValueError(f"{key} must be {value!r} for this SAT comparison; got {actual!r}")


def check_mask():
    rng_state = np.random.get_state()
    try:
        np.random.seed(2027)
        original = get_mask(
            torch.zeros(1, 1, 320, 320), 320, 1,
            type="equispaced1d", acc_factor=4, center_fraction=0.08,
        )[0, 0, 0].numpy()
    finally:
        np.random.set_state(rng_state)

    sat_mask, nacs = create_mask_for_mask_type("equispaced", [0.08], [4])(
        (1, 320, 320, 2), offset=1, seed=None
    )
    sat_lines = np.asarray(sat_mask).reshape(-1)
    if nacs != 26 or not np.array_equal(original, sat_lines):
        raise RuntimeError("AeSPa seed-2027 mask differs from SAT offset-1 mask")
    print(f"Mask aligned: {int(original.sum())}/320 lines; SAT offset=1, ACS={nacs}")


def check_dataset(cfg, dataset=None):
    if dataset is None:
        dataset = MRIDataset(
            root=cfg.files.data_path,
            target_size=int(cfg.files.target_size),
            which_data=str(cfg.files.which_data),
            data_norm_type=str(cfg.files.data_norm_type),
        )
    paths = sorted({Path(row[0]) for row in dataset.slicedata.raw_samples})
    if not paths:
        raise RuntimeError("No H5 volumes were found")
    coil_counts = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            coils = int(handle["kspace"].shape[1])
            coil_counts.append(coils)
            if coils > 15:
                raise RuntimeError(
                    f"{path.name} has {coils} coils: SAT selects a random subset "
                    "of 15, but the original AeSPa dataset does not. "
                    "Exact input alignment needs the same saved coil indices."
                )
    print(
        f"Data check passed: {len(dataset)} slices, {len(paths)} volumes, "
        f"coil range {min(coil_counts)}-{max(coil_counts)} (SAT limit 15)"
    )
    return dataset


def compare_with_sat(dataset, cfg, sat_root, sat_config):
    """Compare actual data tensors for one slice from every H5 volume."""
    sat_root = Path(sat_root).resolve()
    sat_config = Path(sat_config).resolve()
    if not (sat_root / "sat" / "datasets" / "fastmrimc.py").is_file():
        raise FileNotFoundError(f"SAT repository not found at {sat_root}")
    bridge_protocol = detect_sat_bridge_protocol(
        sat_root / "sat" / "models" / "aespa_bridge.py"
    )
    print(f"SAT bridge model operations: {bridge_protocol}")
    sat_cfg = OmegaConf.load(sat_config)
    for key, value in {
        "gt_mode": "rss",
        "maxval_mode": "3d",
        "use_bgmask": False,
        "recon_type": "aespa",
        "Naddtestset": 1,
        "use_compile": False,
        "eval_use_amp": False,
        "aespa_num_steps": int(cfg.hyper_params.epochs),
        "aespa_lr": float(cfg.hyper_params.lr),
        "aespa_aksm_lr": float(cfg.hyper_params.aksmlr),
        "aespa_acs": int(cfg.params.acs),
        "aespa_kspace_masking": int(cfg.params.kspace_masking),
        "aespa_selective_top_k": int(cfg.params.selective_top_k),
        "aespa_csm_update_interval": int(cfg.params.csm_update_iteration),
        "aespa_seed": 2027,
    }.items():
        if sat_cfg.get(key) != value:
            raise ValueError(f"SAT {key} must be {value!r}; got {sat_cfg.get(key)!r}")
    data_cfg = sat_cfg.addtestset_config_0
    for key, value in {
        "which_dataset": "fastmrimc", "which_data": "knee",
        "x_type": "zfkspace", "y_type": "fskspace",
        "take_abs_x": False, "take_abs_y": False,
        "mask_type": "equispaced",
        "center_frac": 0.08, "acc_factor": 4,
        "offset": 1, "data_norm_type": "volume_max",
    }.items():
        if data_cfg.get(key) != value:
            raise ValueError(f"SAT data {key} must be {value!r}; got {data_cfg.get(key)!r}")
    if data_cfg.get("use_npy", False):
        raise ValueError("SAT use_npy must be False to match the original H5 reader")
    if data_cfg.get("Ncoil") not in (None, 15):
        raise ValueError("SAT knee Ncoil must be the default 15")
    if Path(data_cfg.root, "multicoil_val1").resolve() != Path(cfg.files.data_path).resolve():
        raise ValueError("SAT and AeSPa use different H5 data directories")

    # SAT's datasets/__init__.py imports every dataset, including optional
    # pydicom-based modules. Load only the actual FastMRIMC data modules.
    package_name = "_sat_data_alignment_probe"
    package = ModuleType(package_name)
    package.__path__ = [str(sat_root / "sat" / "datasets")]
    sys.modules[package_name] = package
    FastMRIMC = importlib.import_module(f"{package_name}.fastmrimc").FastMRIMC
    ifft2c_pt = importlib.import_module(f"{package_name}.common").ifft2c_pt

    sat_dataset = FastMRIMC(
        which_data=str(data_cfg.which_data),
        root=str(data_cfg.root),
        split="test",
        x_type=str(data_cfg.x_type),
        y_type=str(data_cfg.y_type),
        take_abs_x=bool(data_cfg.take_abs_x),
        take_abs_y=bool(data_cfg.take_abs_y),
        mask_fixed=bool(data_cfg.get("mask_fixed", False)),
        mask_type=str(data_cfg.mask_type),
        center_frac=float(data_cfg.center_frac),
        acc_factor=int(data_cfg.acc_factor),
        offset=int(data_cfg.offset),
        use_npy=False,
        data_norm_type=str(data_cfg.data_norm_type),
        Ncoil=data_cfg.get("Ncoil"),
    )
    if len(sat_dataset) != len(dataset):
        raise RuntimeError("SAT and AeSPa slice counts differ")
    for index, ((ae_path, ae_slice, _), (sat_path, sat_slice, _)) in enumerate(
        zip(dataset.slicedata.raw_samples, sat_dataset.slicedata.raw_samples)
    ):
        if (Path(ae_path).name, ae_slice) != (Path(sat_path).name, sat_slice):
            raise RuntimeError(f"Slice identity differs at index {index}")
    seen = set()
    sample_indices = []
    for index, (path, _, _) in enumerate(dataset.slicedata.raw_samples):
        if path not in seen:
            seen.add(path)
            sample_indices.append(index)

    for index in sample_indices:
        original = dataset[index]
        _, sat_full_kspace, sat_mask, sat_maxval, sat_shape = sat_dataset[index]
        original_kspace = original["kspace"]
        sat_kspace = torch.view_as_complex(sat_full_kspace.contiguous()).numpy()
        coils = original_kspace.shape[0]
        np.testing.assert_allclose(sat_kspace[:coils], original_kspace, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(sat_kspace[coils:], 0, atol=1e-7)
        np.testing.assert_array_equal(sat_shape.numpy(), original["shape_raw"])
        np.testing.assert_allclose(sat_maxval.item(), original["max_val"], rtol=1e-6)

        sat_coils = torch.view_as_complex(ifft2c_pt(sat_full_kspace).contiguous())
        sat_rss = torch.sqrt(torch.sum(torch.abs(sat_coils) ** 2, dim=0)).numpy()
        np.testing.assert_allclose(sat_rss, original["rss"], rtol=1e-5, atol=1e-6)
        sat_lines = sat_mask[0, 0, :, 0].numpy()
        rng_state = np.random.get_state()
        try:
            np.random.seed(2027)
            ae_lines = get_mask(
                torch.zeros(1, 1, 320, 320), 320, 1,
                type="equispaced1d", acc_factor=4, center_fraction=0.08,
            )[0, 0, 0].numpy()
        finally:
            np.random.set_state(rng_state)
        np.testing.assert_array_equal(sat_lines, ae_lines)

    print(f"SAT/AeSPa k-space, RSS, shape, maxval and mask aligned for {len(sample_indices)} volumes")
    return sat_dataset, ifft2c_pt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="conf/AeSPa_fastmri_knee.yaml")
    parser.add_argument("--sat-root", help="SAT repository path for actual tensor comparison")
    parser.add_argument("--sat-config", help="SAT benchmark YAML for actual tensor comparison")
    args = parser.parse_args()
    if bool(args.sat_root) != bool(args.sat_config):
        parser.error("--sat-root and --sat-config must be supplied together")
    cfg = OmegaConf.load(args.config)
    check_config(cfg)
    check_mask()
    dataset = check_dataset(cfg)
    if args.sat_root:
        compare_with_sat(dataset, cfg, args.sat_root, args.sat_config)


if __name__ == "__main__":
    main()

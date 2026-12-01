"""Tests for the 2026-11-27 Hoefling 2024 export (fixed CASCADE spikes) and the configs that point at it."""

from pathlib import Path

import h5py
import hydra
import numpy as np
import pytest

from openretina.data_io.hoefling_2024.responses import filter_responses
from openretina.utils.h5_handling import load_h5_into_dict

CONFIG_DIR = Path(__file__).parents[2] / "configs"
HF_RESPONSES = "https://huggingface.co/datasets/open-retina/open-retina/resolve/main/euler_lab/hoefling_2024/responses/"
ZOH_UPSAMPLING_CONFIGS = [
    ("hoefling_2024_core_readout_high_res_zoh_upsampling", "hoefling_2024_core_readout_high_res"),
    ("hoefling_2024_core_readout_low_res_zoh_upsampling", "hoefling_2024_core_readout_low_res"),
]
# Root attributes of the 2026-11-27 export (values shortened); the 2024 export has none.
EXPORT_ROOT_ATTRS = {
    "cascade_commit": "5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299",
    "cascade_model": "Global_EXC_7.8125Hz_smoothing200ms_causalkernel",
    "created": "2026-11-27",
    "description": "Hoefling 2024 openretina export; CASCADE spikes recomputed with the fixed CASCADE",
}


def _write_export(path: Path, root_attrs: dict[str, str]) -> None:
    """One session in the layout of the Hoefling 2024 export, with the given file-level attributes."""
    with h5py.File(path, "w") as file:
        file.attrs.update(root_attrs)
        session = file.create_group("session_1_ventral1_20200226")
        session.attrs["eye"] = "right"
        session.create_dataset("group_assignment", data=np.array([1, 2, 40]))
        session.create_dataset("d_qi", data=np.array([0.7, 0.1, 0.9]))
        session.create_dataset("chirp_qi", data=np.array([0.1, 0.5, 0.9]))
        session.create_dataset("group_confidences", data=np.full((3, 46), 0.5))


@pytest.mark.parametrize("root_attrs", [{}, EXPORT_ROOT_ATTRS], ids=["2024_export", "2026_export"])
def test_filter_responses_ignores_file_level_attributes(tmp_path, root_attrs):
    path = tmp_path / "responses.h5"
    _write_export(path, root_attrs)

    filtered = filter_responses(
        load_h5_into_dict(path), filter_cell_types=True, cell_types_list=list(range(1, 33)), filter_counts=False
    )

    assert list(filtered) == ["session_1_ventral1_20200226"]
    np.testing.assert_array_equal(filtered["session_1_ventral1_20200226"]["group_assignment"], [1, 2])


@pytest.mark.parametrize("config_name, base_config_name", ZOH_UPSAMPLING_CONFIGS)
def test_zoh_upsampling_config_points_at_new_export_with_delayed_hold(config_name, base_config_name):
    overrides = ["paths.cache_dir=/tmp", "paths.output_dir=/tmp"]
    with hydra.initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = hydra.compose(config_name=config_name, overrides=overrides)
        base = hydra.compose(config_name=base_config_name, overrides=overrides)

    assert cfg.paths.responses_path == HF_RESPONSES + "rgc_natstim_2026-11-27_cascadefix.zip"
    assert cfg.data_io.responses.upsample_method == "zoh_half_frame"
    assert base.paths.responses_path == HF_RESPONSES + "rgc_natstim_2024-08-14.zip"
    assert base.data_io.responses.upsample_method == "linear"
    # everything else comes from the base config
    for key in ["model", "quality_checks", "dataloader", "trainer", "optimizer"]:
        assert cfg[key] == base[key]
    assert cfg.paths.movies_path == base.paths.movies_path

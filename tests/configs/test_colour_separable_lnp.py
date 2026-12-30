"""The colour separable LNP config."""

from pathlib import Path

from hydra import compose, initialize_config_dir

CONFIG_DIR = str(Path(__file__).parents[2] / "configs")


def test_colour_lnp_has_a_temporal_kernel_per_channel() -> None:
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="hoefling_2024_core_readout_low_res_lnp_separable")

    assert cfg.model.core.get("color_squashing_weights") is None
    assert cfg.model.core.cut_first_n_frames + cfg.model.readout.temporal_kernel_size - 1 == 30
    assert cfg.model.readout.temporal_kernel_per_channel
    assert cfg.model.readout.smooth_weight_temporal == 1e3

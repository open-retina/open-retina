"""hoefling_2024 configs state the pixel size of the stimulus they train on."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = Path(__file__).parents[2] / "configs"
CONFIGS = sorted(p.stem for p in CONFIG_DIR.glob("hoefling_2024_*.yaml") if "data_io: hoefling_2024" in p.read_text())
# The low-res movie (18 x 16 pixels) covers the same retina as the high-res one (72 x 64), with 4x bigger pixels
PIXEL_SIZE_UM = {(18, 16): 50.0, (72, 64): 12.5}
# Already on main, outside this change
KNOWN_WRONG = {"hoefling_2024_core_readout_low_res_hyperparams_search"}


@pytest.mark.parametrize(
    "config_name",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True, reason="low-res pixel size not set"))
        if name in KNOWN_WRONG
        else name
        for name in CONFIGS
    ],
)
def test_pixel_size_matches_the_stimulus_resolution(config_name: str) -> None:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name=config_name)
    resolution = tuple(cfg.model.in_shape[-2:])
    assert cfg.data_io.data_info.retina_pixel_size_um == PIXEL_SIZE_UM[resolution]

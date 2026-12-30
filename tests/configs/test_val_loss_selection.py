"""Configs that select on the validation Poisson loss use the *_val_loss options of the lr_scheduler and
training_callbacks groups, which other options of those groups replace cleanly."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIG_DIR = Path(__file__).parents[2] / "configs"
CONFIGS = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if "early_stopping_val_loss" in p.read_text())
CORRELATION = ["training_callbacks=[early_stopping,lr_monitor,model_checkpoint]"]
# Configs whose model takes the optimizer and lr_scheduler groups (UnifiedCoreReadout)
UNIFIED_CONFIGS = [name for name in CONFIGS if "- lr_scheduler:" in (CONFIG_DIR / f"{name}.yaml").read_text()]


def compose_config(config_name: str, overrides: list[str] | None = None):
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name=config_name, overrides=overrides or [])


def test_configs_are_found() -> None:
    assert "hoefling_2024_sc_low_res_lnp_grey" in CONFIGS
    assert "hoefling_2024_core_readout_low_res_lnp_grey_separable" in CONFIGS


@pytest.mark.parametrize("config_name", CONFIGS)
def test_every_criterion_follows_the_validation_loss_after_the_same_warm_up(config_name: str) -> None:
    cfg = compose_config(config_name)
    callbacks = cfg.training_callbacks
    assert (callbacks.early_stopping.monitor, callbacks.early_stopping.mode) == ("val_loss", "min")
    assert (callbacks.model_checkpoint.monitor, callbacks.model_checkpoint.mode) == ("val_loss", "min")
    assert callbacks.model_checkpoint.filename.startswith("{epoch:02d}_{val_loss:")
    assert callbacks.early_stopping.warmup_epochs == 30
    if "scheduler_metric" in cfg.model:  # models that build their own optimizer and scheduler
        assert cfg.model.scheduler_metric == "poisson"
        assert cfg.model.scheduler_warmup_epochs == 30
    else:
        assert (cfg.lr_scheduler.monitor, cfg.lr_scheduler.mode) == ("val_loss", "min")
        assert cfg.lr_scheduler.warmup_epochs == 30


@pytest.mark.parametrize("config_name", CONFIGS)
def test_models_with_their_own_optimizer_have_no_optimizer_groups(config_name: str) -> None:
    """Overriding an optimizer or scheduler such a model ignores fails, instead of being silently dropped."""
    cfg = compose_config(config_name)
    if "scheduler_metric" not in cfg.model:
        pytest.skip("the model takes the optimizer and lr_scheduler groups")
    assert "optimizer" not in cfg and "lr_scheduler" not in cfg
    with pytest.raises(Exception, match="optimizer"):
        compose_config(config_name, ["optimizer=sgd"])


@pytest.mark.parametrize("config_name", UNIFIED_CONFIGS)
def test_another_scheduler_replaces_the_val_loss_one(config_name: str) -> None:
    cfg = compose_config(config_name, ["lr_scheduler=step_lr"])
    assert cfg.lr_scheduler._target_ == "torch.optim.lr_scheduler.StepLR"
    assert "warmup_epochs" not in cfg.lr_scheduler


@pytest.mark.parametrize("config_name", CONFIGS)
def test_dropping_early_stopping_keeps_it_dropped(config_name: str) -> None:
    cfg = compose_config(config_name, ["training_callbacks=[model_checkpoint_val_loss]"])
    assert set(cfg.training_callbacks) == {"model_checkpoint"}


@pytest.mark.parametrize("config_name", UNIFIED_CONFIGS)
def test_the_correlation_options_restore_the_base_defaults(config_name: str) -> None:
    cfg = compose_config(config_name, ["lr_scheduler=reduce_lr_on_plateau", *CORRELATION])
    callbacks = cfg.training_callbacks
    assert callbacks.early_stopping._target_ == "lightning.pytorch.callbacks.EarlyStopping"
    assert (callbacks.early_stopping.monitor, callbacks.early_stopping.min_delta) == ("val_evaluation_loss", 0.001)
    assert callbacks.model_checkpoint.monitor == "val_evaluation_loss"
    assert cfg.lr_scheduler._target_ == "torch.optim.lr_scheduler.ReduceLROnPlateau"
    assert cfg.lr_scheduler.monitor == "val_evaluation_loss"

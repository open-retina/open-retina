"""Tests for the upsampling of Hoefling 2024 traces onto the 30 Hz stimulus grid."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from openretina.data_io.hoefling_2024.responses import (
    _upsample_triggertimes,
    make_final_responses,
    upsample_all_responses,
    upsample_traces,
)

HOEFLING_DATA_IO_CONFIG = Path(__file__).parents[2] / "configs" / "data_io" / "hoefling_2024.yaml"

DT = 0.128  # native imaging frame interval (7.8125 Hz)
N_SAMPLES = 40
STEP_IDX = 10
HOLD_DELAYS = [("zoh", 0.0), ("zoh_half_frame", 0.5)]  # hold start after each sample, in native frames


def _legacy_upsample_traces(triggertimes, traces, tracestimes, stim_id, target_fr=30, norm_by_std=True):
    """Verbatim copy of `upsample_traces` before `upsample_method` existed (openretina dcc408f)."""
    if stim_id == 1:
        chirp_starts = triggertimes[::2]
        upsampled_triggertimes = _upsample_triggertimes(32.98999999, 33, chirp_starts, target_fr)
    elif stim_id == 2:
        upsampled_triggertimes = _upsample_triggertimes(4.054001, 4.1, triggertimes, target_fr)
    elif stim_id == 5:
        upsampled_triggertimes = _upsample_triggertimes(4.9666667, 5, triggertimes, target_fr)
    else:
        raise NotImplementedError(f"Stimulus ID {stim_id} not implemented")

    upsampled_responses = np.zeros((traces.shape[0], len(upsampled_triggertimes)))
    for i in range(traces.shape[0]):
        upsampled_responses[i] = np.interp(upsampled_triggertimes, tracestimes[i].ravel(), traces[i].ravel())

    if norm_by_std:
        upsampled_responses = upsampled_responses / np.std(upsampled_responses, axis=1, keepdims=True)

    return upsampled_responses


def _movie_grid(triggers=(0.0,)) -> np.ndarray:
    return _upsample_triggertimes(4.9666667, 5, np.asarray(triggers), 30)


def _step_roi(offset: float = 0.0, jitter: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Native trace that is 0 before sample STEP_IDX and 1 from it on."""
    times = offset + DT * np.arange(N_SAMPLES)
    if jitter:
        times = times + np.random.default_rng(0).uniform(-0.003, 0.003, N_SAMPLES)
    values = (np.arange(N_SAMPLES) >= STEP_IDX).astype(float)
    return times, values


def _upsample_one(times, values, method):
    return upsample_traces(
        triggertimes=np.array([0.0]),
        traces=values[None],
        tracestimes=times[None, :, None],  # column-shaped per ROI, as some exports store it
        stim_id=5,
        norm_by_std=False,
        upsample_method=method,
    )[0]


@pytest.mark.parametrize("norm_by_std", [True, False])
@pytest.mark.parametrize("stim_id, triggers", [(5, [0.0, 5.004, 10.008]), (1, [0.0, 5.004]), (2, [0.0, 4.054])])
def test_linear_is_bit_identical_to_legacy(norm_by_std, stim_id, triggers):
    rng = np.random.default_rng(1)
    n_rois, n_samples = 3, 300
    offsets = rng.uniform(0, 0.126, n_rois)[:, None]
    tracestimes = offsets + DT * np.arange(n_samples)[None]
    traces = rng.exponential(size=(n_rois, n_samples)).astype(np.float32)
    triggertimes = np.asarray(triggers)

    legacy = _legacy_upsample_traces(triggertimes, traces, tracestimes, stim_id, norm_by_std=norm_by_std)
    new = upsample_traces(triggertimes, traces, tracestimes, stim_id, norm_by_std=norm_by_std, upsample_method="linear")
    default = upsample_traces(triggertimes, traces, tracestimes, stim_id, norm_by_std=norm_by_std)

    assert np.array_equal(new, legacy)
    assert np.array_equal(default, legacy)


@pytest.mark.parametrize("method, delay_frames", HOLD_DELAYS)
def test_step_never_leads(method, delay_frames):
    times, values = _step_roi(jitter=True)
    grid = _movie_grid()
    out = _upsample_one(times, values, method)

    onset = times[STEP_IDX] + delay_frames * np.median(np.diff(times))
    if delay_frames > 0:  # grid points between the sample and the hold start, or this proves nothing
        assert np.any((grid >= times[STEP_IDX]) & (grid < onset))
    assert np.all(out[grid < onset] == 0)
    assert np.all(out[(grid >= onset) & (grid <= times[-1])] == 1)


def test_linear_leads_documents_bug():
    times, values = _step_roi()
    grid = _movie_grid()
    out = _upsample_one(times, values, "linear")

    assert np.any(out[grid < times[STEP_IDX]] > 0)


@pytest.mark.parametrize("method, delay_frames", HOLD_DELAYS)
def test_per_roi_offsets_respected(method, delay_frames):
    grid = _movie_grid()
    (t_a, v_a), (t_b, v_b) = _step_roi(offset=0.0), _step_roi(offset=0.1)
    out = upsample_traces(
        triggertimes=np.array([0.0]),
        traces=np.stack([v_a, v_b]),
        tracestimes=np.stack([t_a, t_b]),
        stim_id=5,
        norm_by_std=False,
        upsample_method=method,
    )

    first_a, first_b = np.argmax(out[0] == 1), np.argmax(out[1] == 1)
    assert first_a != first_b
    assert grid[first_a] >= t_a[STEP_IDX] + delay_frames * DT
    assert grid[first_b] >= t_b[STEP_IDX] + delay_frames * DT


@pytest.mark.parametrize("method, delay_frames", [("linear", 0.0), *HOLD_DELAYS])
def test_edges_clamp_like_interp(method, delay_frames):
    times = 0.5 + DT * np.arange(20)  # covers 0.5 s .. 2.93 s of the 0 .. 4.97 s grid
    values = np.random.default_rng(2).normal(size=len(times))
    grid = _movie_grid()
    out = _upsample_one(times, values, method)

    shift = delay_frames * DT
    assert np.all(out[grid < times[0] + shift] == values[0])
    assert np.all(out[grid >= times[-1] + shift] == values[-1])


def test_unknown_method_raises():
    times, values = _step_roi()
    with pytest.raises(ValueError, match="linear"):
        _upsample_one(times, values, "cubic")


def test_upsample_all_responses_passes_method():
    times, values = _step_roi()
    data = {
        "field_1": {
            "natural_spikes": values[None],
            "natural_traces_times": times[None],
            "natural_trigger_times": np.array([[0.0]]),
        }
    }

    linear = upsample_all_responses(data, "natural", "spikes", norm_by_std=False)["field_1"]["responses_final"]
    zoh = upsample_all_responses(data, "natural", "spikes", norm_by_std=False, upsample_method="zoh")["field_1"][
        "responses_final"
    ]
    expected = upsample_traces(np.array([0.0]), values[None], times[None], 5, norm_by_std=False, upsample_method="zoh")

    assert not np.array_equal(linear, zoh)
    assert np.array_equal(zoh, expected)


def test_make_final_responses_passes_method():
    clip_length, n_clips = 150, 123  # Hoefling natural movie: 123 clips, 3 x 5 test clips + 108 train/val
    triggers = 5.004 * np.arange(n_clips)
    times = DT * np.arange(int((triggers[-1] + 5.1) / DT))
    values = np.random.default_rng(3).exponential(size=len(times))
    data = {
        "field_1": {
            "natural_spikes": values[None],
            "natural_traces_times": times[None],
            "natural_trigger_times": triggers[None],
            "eye": "right",
            "scan_sequence_idx": 0,
            "group_assignment": np.array([1]),
            "roi_ids": np.array([1]),
            "roi_mask": -np.ones((64, 64)),
        }
    }

    final = make_final_responses(data, "natural", "spikes", norm_by_std=False, upsample_method="zoh_half_frame")
    upsampled = upsample_traces(
        triggers, values[None], times[None], 5, norm_by_std=False, upsample_method="zoh_half_frame"
    )
    expected_train = np.concatenate(
        [upsampled[:, 5 * clip_length : 59 * clip_length], upsampled[:, 64 * clip_length : 118 * clip_length]], axis=1
    )

    assert np.array_equal(final["field_1"].train, expected_train)


def test_hydra_config_exposes_method():
    config = OmegaConf.load(HOEFLING_DATA_IO_CONFIG)

    assert config.responses.upsample_method == "linear"


@pytest.mark.parametrize("method", ["linear", "zoh", "zoh_half_frame"])
def test_mismatched_times_and_values_raise(method):
    times, values = _step_roi()
    with pytest.raises(ValueError):
        _upsample_one(times[:-5], values, method)

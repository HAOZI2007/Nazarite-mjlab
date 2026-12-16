"""Tests for vectorized mjlab replay semantics."""

import numpy as np
import pytest
import torch

from Real2Sim.config import NUM_PARAMETERS
from Real2Sim.data import Trajectory
from Real2Sim.simulator import XZ2BatchReplay, delayed_sample_indices


def test_command_delay_zero_and_one_step_have_expected_indices():
    delays = torch.tensor([0, 1, 3])
    assert delayed_sample_indices(0, delays).tolist() == [0, 0, 0]
    assert delayed_sample_indices(1, delays).tolist() == [1, 0, 0]
    assert delayed_sample_indices(3, delays).tolist() == [3, 2, 0]


def test_mjlab_replay_scores_a_population_and_returns_states():
    time = np.arange(4, dtype=np.float64) * 0.005
    positions = np.tile([0.0, 0.978, -1.84] * 4, (len(time), 1))
    trajectory = Trajectory(time, positions.copy(), positions.copy())
    parameters = np.zeros((2, NUM_PARAMETERS), dtype=np.float64)
    parameters[:, :12] = 0.025392063
    parameters[1, -1] = 1

    replay = XZ2BatchReplay(population_size=2, device="cpu")
    scores, states = replay.score(trajectory, parameters, return_states=True)

    assert scores.shape == (2,)
    assert states.shape == (2, len(time), 12)
    assert np.all(np.isfinite(scores))
    assert np.all(np.isfinite(states))
    np.testing.assert_allclose(states[:, 0], np.tile(positions[0], (2, 1)), atol=1e-6)

    hardware_time = np.arange(3, dtype=np.float64) * 0.02
    hardware_positions = np.tile(positions[0], (len(hardware_time), 1))
    hardware_trajectory = Trajectory(
        hardware_time, hardware_positions.copy(), hardware_positions.copy()
    )
    hardware_scores = replay.score(hardware_trajectory, parameters)
    assert hardware_scores.shape == (2,)
    assert np.all(np.isfinite(hardware_scores))

    wrong_rate_time = np.arange(4, dtype=np.float64) * 0.007
    wrong_rate = Trajectory(wrong_rate_time, positions.copy(), positions.copy())
    with pytest.raises(ValueError, match="integer multiple"):
        replay.score(wrong_rate, parameters)

"""XZ2 chirp command generation tests."""

import numpy as np

from Real2Sim.chirp import generate_chirp, save_chirp
from Real2Sim.config import DEFAULT_INITIAL_POSITION, JOINT_NAMES


def test_default_chirp_is_half_amplitude_and_within_joint_limits(tmp_path):
    excitation = generate_chirp()
    excursion = np.abs(excitation.target_position - DEFAULT_INITIAL_POSITION)
    expected_amplitude = np.tile([0.125, 0.25, 0.5], 4)

    assert excitation.target_position.shape == (4001, len(JOINT_NAMES))
    assert excitation.time[0] == 0.0
    assert np.isclose(excitation.time[-1], 20.0)
    assert np.isclose(excitation.frequency[0], 0.1)
    assert np.isclose(excitation.frequency[-1], 10.0)
    assert np.all(excursion.max(axis=0) <= expected_amplitude + 1e-12)
    np.testing.assert_array_equal(
        excitation.target_position[0], DEFAULT_INITIAL_POSITION
    )

    path = save_chirp(excitation, tmp_path / "xz2_targets.npz")
    with np.load(path) as saved:
        assert saved["target_position"].shape == excitation.target_position.shape
        np.testing.assert_array_equal(saved["joint_names"], JOINT_NAMES)


def test_chirp_rejects_excursion_that_exceeds_joint_limits():
    import pytest

    with pytest.raises(ValueError, match="joint limit"):
        generate_chirp(amplitude_scale=1.0)

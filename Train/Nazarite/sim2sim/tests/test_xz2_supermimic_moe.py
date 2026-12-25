"""Check the XZ2 SuperMimic-MoE sim2sim contract."""

from pathlib import Path
import json

import numpy as np
import pytest

from sim2sim.xz2.him.main import JOINT_NAMES
from sim2sim.xz2.supermimic_moe.main import (
    ACTION_SCALE,
    DEFAULT_Q,
    FOOT_GEOM_NAMES,
    FOOT_SLIDE_FRICTION,
    SCENE,
    STANCE_PRECOMP,
    SuperMimicXZ2IO,
    build_observation,
)
from sim2sim.xz2.supermimic_moe.policy import (
    ACTION_DIM,
    FRAME_DIM,
    HISTORY_LENGTH,
    OBS_DIM,
    SuperMimicMoEPolicy,
)

POLICY = Path(__file__).parents[1] / "xz2/supermimic-moe/policy.onnx"


def test_supermimic_xz2_io_matches_training_control_contract():
    io = SuperMimicXZ2IO(SCENE, (0.0, 0.0, 0.34), 0.0)
    assert io.model.nu == ACTION_DIM
    assert io.model.opt.timestep == pytest.approx(0.005)
    assert io.control_dt == pytest.approx(0.02)
    np.testing.assert_allclose(io.model.actuator_gainprm[:, 0], 35.5)
    np.testing.assert_allclose(io.model.actuator_biasprm[:, 1], -35.5)
    np.testing.assert_allclose(io.model.actuator_biasprm[:, 2], -1.8)
    foot_geom_ids = [io.model.geom(name).id for name in FOOT_GEOM_NAMES]
    np.testing.assert_allclose(
        io.model.geom_friction[foot_geom_ids, 0], FOOT_SLIDE_FRICTION
    )
    np.testing.assert_allclose(
        io.model.geom_friction[foot_geom_ids, 1:], np.tile([0.02, 0.01], (4, 1))
    )
    assert [io.model.joint(i).name for i in range(1, 13)] == JOINT_NAMES
    np.testing.assert_allclose(io.default_q, DEFAULT_Q)
    np.testing.assert_allclose(io.action_offset, DEFAULT_Q + STANCE_PRECOMP)
    np.testing.assert_array_equal(io.action_scale, ACTION_SCALE)
    np.testing.assert_allclose(io.data.ctrl[io.ctrl_ids], DEFAULT_Q + STANCE_PRECOMP)


def test_policy_history_order_reset_and_action_contract():
    if not POLICY.is_file():
        pytest.skip("Exported SuperMimic-MoE ONNX policy is unavailable")
    policy = SuperMimicMoEPolicy(POLICY, joint_names=JOINT_NAMES)
    metadata_path = POLICY.with_suffix(".json")
    assert metadata_path.is_file()
    metadata = json.loads(metadata_path.read_text())
    assert metadata["iteration"] == 77000
    assert metadata["history_length"] == HISTORY_LENGTH
    assert metadata["observation_dim"] == FRAME_DIM
    first = np.linspace(-0.2, 0.2, FRAME_DIM, dtype=np.float32)
    action = policy.step(first)
    assert policy.history is not None
    assert policy.history.shape == (HISTORY_LENGTH, FRAME_DIM)
    np.testing.assert_array_equal(policy.history, np.repeat(first[None, :], 5, axis=0))
    assert action.shape == (ACTION_DIM,)
    assert np.isfinite(action).all()

    second = first + 0.1
    policy.step(second)
    assert policy.history is not None
    np.testing.assert_array_equal(policy.history[-1], second)
    np.testing.assert_array_equal(policy.history[-2], first)
    policy.reset()
    assert policy.history is None
    np.testing.assert_array_equal(policy.last_action, np.zeros(ACTION_DIM))


def test_one_observation_is_finite_and_scaled_in_training_order():
    io = SuperMimicXZ2IO(SCENE, (0.0, 0.0, 0.34), 0.0)
    command = np.array([0.8, -0.4, 0.3], dtype=np.float32)
    last_action = np.linspace(-1.0, 1.0, ACTION_DIM, dtype=np.float32)
    frame = build_observation(io, command, last_action)
    assert OBS_DIM == FRAME_DIM * HISTORY_LENGTH == 225
    assert frame.shape == (FRAME_DIM,)
    np.testing.assert_allclose(frame[0:3], io.get_sensor("imu_ang_vel") * 0.25)
    np.testing.assert_allclose(frame[6:9], command * [0.5, 1.0, 1.0])
    np.testing.assert_allclose(frame[33:45], last_action)
    assert np.isfinite(frame).all()

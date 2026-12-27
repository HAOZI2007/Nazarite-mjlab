"""Check the XZ2 SuperMimic-MoE sim2sim contract."""

import json
from pathlib import Path

import numpy as np
import pytest

from sim2sim.xz2.him.main import ACTION_SCALE, DEFAULT_Q, JOINT_NAMES
from sim2sim.xz2.supermimic_moe.export import RUN
from sim2sim.xz2.supermimic_moe.main import (
    SCENE,
    SuperMimicXZ2IO,
    build_observation,
)
from sim2sim.xz2.supermimic_moe.policy import (
    ACTION_DIM,
    FRAME_DIM,
    HISTORY_LENGTH,
    LEGACY_FRAME_DIM,
    OBS_DIM,
    SuperMimicMoEPolicy,
)

POLICY = Path(__file__).parents[1] / "xz2/supermimic-moe/policy.onnx"


def test_supermimic_xz2_io_matches_training_control_contract():
    io = SuperMimicXZ2IO(SCENE, (0.0, 0.0, 0.34), 0.0)
    assert io.model.nu == ACTION_DIM
    assert io.model.opt.timestep == pytest.approx(0.005)
    assert io.control_dt == pytest.approx(0.02)
    kp = np.array([32.5, 32.5, 35.5] * 4)
    kd = np.array([1.9, 1.9, 1.8] * 4)
    np.testing.assert_allclose(io.model.actuator_gainprm[io.ctrl_ids, 0], kp)
    np.testing.assert_allclose(io.model.actuator_biasprm[io.ctrl_ids, 1], -kp)
    np.testing.assert_allclose(io.model.actuator_biasprm[io.ctrl_ids, 2], -kd)
    for leg in ("FL", "FR", "RR", "RL"):
        foot = io.model.geom(f"{leg}_foot_link_collision")
        np.testing.assert_allclose(foot.friction, [0.4, 0.02, 0.01])
    assert [io.model.joint(i).name for i in range(1, 13)] == JOINT_NAMES
    np.testing.assert_allclose(io.default_q, DEFAULT_Q)
    np.testing.assert_allclose(io.action_offset, DEFAULT_Q)
    np.testing.assert_array_equal(io.action_scale, ACTION_SCALE)
    np.testing.assert_allclose(io.data.ctrl[io.ctrl_ids], DEFAULT_Q)


def test_exported_actuators_match_training_snapshot():
    snapshot = RUN / "task_config.json"
    if not POLICY.is_file() or not snapshot.is_file():
        pytest.skip("Requires local training snapshot and exported ONNX")
    cfg = json.loads(snapshot.read_text())["config"]
    control = cfg["control"]
    policy = SuperMimicMoEPolicy(POLICY, joint_names=JOINT_NAMES)
    assert policy.actuator_limits is not None
    io = SuperMimicXZ2IO(SCENE, tuple(cfg["init_state"]["pos"]), 0.0)
    model = io.model
    # Ensure matching HIM defaults cannot mask a missing policy override.
    model.dof_armature[io.qvel_ids] = 0
    model.actuator_forcerange[io.ctrl_ids] = [-10, 10]
    model.actuator_gainprm[io.ctrl_ids, 0] = 5
    io.configure_policy(policy)
    assert io.velocity_limit == control["velocity_limit"]
    assert io.decimation == control["decimation"]
    assert model.opt.timestep == cfg["sim"]["timestep"]
    for i, name in enumerate(JOINT_NAMES):
        kind = name.split("_")[1]
        act = io.ctrl_ids[i]
        joint = model.joint(name)
        assert model.actuator_trnid[act, 0] == joint.id
        assert model.dof_armature[joint.dofadr[0]] == control["armature"][kind]
        assert model.actuator_forcelimited[act]
        limit = control["effort_limit"][kind]
        np.testing.assert_allclose(model.actuator_forcerange[act], [-limit, limit])
        kp, kd = control["stiffness"][kind], control["damping"][kind]
        assert model.actuator_gainprm[act, 0] == kp
        np.testing.assert_allclose(model.actuator_biasprm[act, :3], [0, -kp, -kd])
        assert io.action_scale[i] == control["action_scales"][kind]
        assert io.action_offset[i] == pytest.approx(cfg["init_state"]["default_joint"][name])


def test_policy_history_order_reset_and_action_contract():
    if not POLICY.is_file():
        pytest.skip("Exported SuperMimic-MoE ONNX policy is unavailable")
    policy = SuperMimicMoEPolicy(POLICY, joint_names=JOINT_NAMES)
    metadata_path = POLICY.with_suffix(".json")
    assert metadata_path.is_file()
    metadata = json.loads(metadata_path.read_text())
    assert metadata["history_length"] == HISTORY_LENGTH
    assert metadata["observation_dim"] == policy.frame_dim
    np.testing.assert_array_equal(policy.action_scales, metadata["action_scales"])
    first = np.linspace(-0.2, 0.2, policy.frame_dim, dtype=np.float32)
    action = policy.step(first)
    assert policy.history is not None
    assert policy.history.shape == (HISTORY_LENGTH, policy.frame_dim)
    np.testing.assert_array_equal(policy.history, np.repeat(first[None, :], 5, axis=0))
    assert action.shape == (ACTION_DIM,)
    assert np.isfinite(action).all()

    second = first + 0.1
    policy.step(second)
    assert policy.history is not None
    np.testing.assert_array_equal(policy.history[-1], second)
    np.testing.assert_array_equal(policy.history[-2], first)
    assert policy.episode_step == 2
    policy.reset()
    assert policy.episode_step == 0
    assert policy.history is None
    np.testing.assert_array_equal(policy.last_action, np.zeros(ACTION_DIM))


def test_legacy_observation_keeps_old_scales():
    io = SuperMimicXZ2IO(SCENE, (0.0, 0.0, 0.34), 0.0)
    command = np.array([0.8, -0.4, 0.3], dtype=np.float32)
    last_action = np.linspace(-1.0, 1.0, ACTION_DIM, dtype=np.float32)
    frame = build_observation(io, command, last_action, period=None)
    assert LEGACY_FRAME_DIM * HISTORY_LENGTH == 225
    assert frame.shape == (LEGACY_FRAME_DIM,)
    np.testing.assert_allclose(frame[0:3], io.get_sensor("imu_ang_vel") * 0.25)
    np.testing.assert_allclose(frame[6:9], command * [0.5, 1.0, 1.0])
    np.testing.assert_allclose(frame[33:45], last_action)
    assert np.isfinite(frame).all()


def test_reference_frame_and_gait_clock():
    io = SuperMimicXZ2IO(SCENE, (0.0, 0.0, 0.306), 0.0)
    command = np.array([0.8, -0.4, 0.3], dtype=np.float32)
    action = np.linspace(-1, 1, ACTION_DIM, dtype=np.float32)
    frame = build_observation(io, command, action, episode_step=5)
    assert OBS_DIM == FRAME_DIM * HISTORY_LENGTH == 235
    assert frame.shape == (FRAME_DIM,)
    np.testing.assert_allclose(frame[:3], io.get_sensor("imu_ang_vel"))
    np.testing.assert_allclose(frame[6:18], io.get_joint_pos() - io.default_q)
    np.testing.assert_allclose(frame[18:30], io.get_joint_vel())
    np.testing.assert_array_equal(frame[30:42], action)
    np.testing.assert_array_equal(frame[42:45], command)
    np.testing.assert_allclose(frame[45:], [np.sqrt(3) / 2, 0.5])
    still = build_observation(io, np.zeros(3), action, episode_step=5)
    np.testing.assert_array_equal(still[45:], [0, 0])
    wrap = build_observation(io, command, action, episode_step=30)
    np.testing.assert_allclose(wrap[45:], [0, 1], atol=1e-6)

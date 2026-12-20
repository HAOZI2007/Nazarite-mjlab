"""Verify the XZ2 HIM sim2sim deployment contract."""

import mujoco
import numpy as np
import pytest
import yaml

from sim2sim.shared.him.observation import HIMObservationBuilder
from sim2sim.shared.him.policy import HIMPolicy
from sim2sim.xz2.him.main import (
    ACTION_OFFSET,
    ACTION_SCALE,
    CONTROL_DT,
    DEFAULT_POLICY,
    DEFAULT_Q,
    JOINT_NAMES,
    PHYSICS_DT,
    RUN,
    SCENE,
    XZ2IO,
)


def test_xz2_io_matches_robot_and_training_control_contract():
    io = XZ2IO(SCENE, (0.0, 0.0, 0.306), 0.0)
    assert io.model.nu == 12
    assert io.model.opt.timestep == pytest.approx(PHYSICS_DT)
    assert CONTROL_DT == pytest.approx(0.02)
    assert [io.model.joint(i).name for i in range(1, 13)] == JOINT_NAMES
    np.testing.assert_allclose(io.get_joint_pos(), DEFAULT_Q)
    np.testing.assert_allclose(io.data.ctrl[io.ctrl_ids], ACTION_OFFSET)
    np.testing.assert_allclose(io.model.dof_armature[io.qvel_ids], 0.025392063)
    np.testing.assert_allclose(
        io.model.actuator_gainprm[:, 0], [32.5, 32.5, 35.5] * 4
    )
    np.testing.assert_allclose(io.model.actuator_biasprm[:, 2], [-1.9, -1.9, -1.8] * 4)
    np.testing.assert_allclose(io.model.actuator_forcerange, [[-31.7, 31.7]] * 12)
    assert io.model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    config_path = RUN / "params/env.yaml"
    config = yaml.load(config_path.read_text(), Loader=yaml.BaseLoader)
    offsets = config["actions"]["joint_pos"]["offset"]
    expected = np.array([float(offsets[name]) for name in JOINT_NAMES])
    np.testing.assert_allclose(ACTION_OFFSET, expected, atol=1e-7, rtol=0)
    joints = config["scene"]["entities"]["robot"]["init_state"]["joint_pos"]
    expected_default = np.array([float(joints[name]) for name in JOINT_NAMES])
    np.testing.assert_allclose(DEFAULT_Q, expected_default, atol=1e-7, rtol=0)
    assert float(config["scene"]["entities"]["robot"]["init_state"]["pos"][2]) == pytest.approx(
        0.306
    )
    np.testing.assert_array_equal(ACTION_SCALE, 0.25)

    obs = HIMObservationBuilder().build(io, np.zeros(3), np.zeros(12))
    assert obs.shape == (282,)
    assert np.isfinite(obs).all()
    io.reset()
    np.testing.assert_allclose(io.data.qpos[:3], [0.0, 0.0, 0.306])
    np.testing.assert_allclose(io.data.ctrl[io.ctrl_ids], ACTION_OFFSET)


def test_checkpoint_matches_saved_onnx_export():
    checkpoint = DEFAULT_POLICY
    export = RUN / "policy.onnx"
    if not checkpoint.exists() or not export.exists():
        pytest.skip("Local XZ2 HIM checkpoint or ONNX export is unavailable")
    torch_policy = HIMPolicy(checkpoint, joint_names=JOINT_NAMES)
    onnx_policy = HIMPolicy(export, joint_names=JOINT_NAMES)
    obs = np.random.default_rng(11).normal(size=282).astype(np.float32)
    np.testing.assert_allclose(
        torch_policy.step(obs), onnx_policy.step(obs), atol=2e-5, rtol=2e-5
    )

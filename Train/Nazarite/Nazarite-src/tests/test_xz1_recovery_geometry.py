"""Geometry-safe pose bank shared by XZ1 getup resets and evaluation."""

import mujoco
import numpy as np
import pytest

from mjlab.utils.lab_api.string import resolve_matching_names_values
from nazarite.config.robot_config.xz1_cfg import XZ1_INIT_STATE, get_spec
from nazarite.mdp.xz1.frnet import FALL_CASES, build_flat_reset_bank


@pytest.fixture(scope="module")
def native_robot():
    spec = get_spec()
    spec.worldbody.add_geom(
        name="test_ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.1)
    )
    model = spec.compile()
    names = tuple(
        model.joint(i).name
        for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    )
    assert XZ1_INIT_STATE.joint_pos is not None
    _, ordered, values = resolve_matching_names_values(XZ1_INIT_STATE.joint_pos, names)
    assert tuple(ordered) == names
    return model, names, np.asarray(values)


def test_pose_bank_has_floor_clearance_real_supine_and_low_belly(native_robot):
    model, names, defaults = native_robot
    bank = build_flat_reset_bank(model, names, defaults, prefix="", samples_per_case=8)
    data = mujoco.MjData(model)
    addresses = np.array([model.joint(name).qposadr[0] for name in names])
    ground_id = model.geom("test_ground").id
    collision_ids = [
        geom_id
        for geom_id in range(model.ngeom)
        if model.geom_bodyid[geom_id] != 0
        and (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id])
    ]
    for case_id, case in enumerate(FALL_CASES):
        for pose in bank[case_id]:
            data.qpos[:3] = (0, 0, pose[0])
            data.qpos[3:7] = pose[1:5]
            data.qpos[addresses] = pose[5:]
            mujoco.mj_kinematics(model, data)
            # Check against MuJoCo's geometry distance API, independently of
            # the analytic support functions used to construct the pose bank.
            distances = [
                mujoco.mj_geomDistance(model, data, ground_id, geom_id, 2.0, None)
                for geom_id in collision_ids
            ]
            assert min(distances) == pytest.approx(0.008, abs=1e-6)
            rotation = data.xmat[model.body("base_link").id].reshape(3, 3)
            if case == "back":
                assert rotation[2, 2] < -0.95  # Feet point upwards.
            if case == "belly":
                assert pose[0] < 0.25  # Not an already-standing reset.
            if case == "standing":
                np.testing.assert_allclose(pose[5:], defaults)

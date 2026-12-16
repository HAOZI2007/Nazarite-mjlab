"""Shared XZ1 recovery pose geometry and sustained-standing diagnostics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.managers.manager_base import ManagerTermBase
from nazarite.FRNet.common.mdp.frnet_terminations import stable_recovery_mask

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.metrics_manager import MetricsTermCfg


FALL_CASES = ("left_side", "right_side", "back", "belly", "semi_fallen", "standing")
"""Pose-bank axis order. Back means supine; belly means upright but folded."""


def collision_bottoms(
    model: mujoco.MjModel, data: mujoco.MjData, prefix: str
) -> np.ndarray:
    """Lowest world Z of each collidable robot primitive, excluding visual meshes."""
    bottoms = []
    for geom_id in range(model.ngeom):
        if model.geom_bodyid[geom_id] == 0:
            continue
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom_id]
        )
        if not body_name or not body_name.startswith(prefix):
            continue
        if not (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
            continue
        kind = model.geom_type[geom_id]
        size = model.geom_size[geom_id]
        z_axis = data.geom_xmat[geom_id].reshape(3, 3)[2]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = size[0]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            extent = np.abs(z_axis) @ size
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + abs(z_axis[2]) * size[1]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            extent = np.linalg.norm(z_axis[:2]) * size[0] + abs(z_axis[2]) * size[1]
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            extent = np.linalg.norm(z_axis * size)
        else:
            raise ValueError("XZ1 flat recovery requires primitive collision geometry")
        bottoms.append(data.geom_xpos[geom_id, 2] - extent)
    if not bottoms:
        raise ValueError("No collidable XZ1 primitives found")
    return np.asarray(bottoms)


def build_flat_reset_bank(
    model: mujoco.MjModel,
    joint_names: tuple[str, ...],
    default_joint_pos: np.ndarray,
    *,
    prefix: str = "robot/",
    seed: int = 42,
    samples_per_case: int = 64,
    clearance: float = 0.008,
    side_roll_range: tuple[float, float] | None = None,
    back_roll_range: tuple[float, float] | None = None,
    joint_noise: float = 0.12,
    folded_probability: float = 0.0,
) -> np.ndarray:
    """Precompute near-ground poses from actual XZ1 collision geometry once.

    Layout is [6 families, samples, root_z + quaternion(wxyz) + 12 joints].
    Runtime sampling adds arbitrary yaw and XY; neither changes ground clearance.
    """
    if samples_per_case < 1 or clearance <= 0:
        raise ValueError("samples_per_case and clearance must be positive")
    if joint_noise < 0 or not 0 <= folded_probability <= 1:
        raise ValueError("Invalid joint diversity settings")
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    root = model.joint(prefix + "floating_base_joint").qposadr[0]
    joint_ids = np.array([model.joint(prefix + name).id for name in joint_names])
    addresses = model.jnt_qposadr[joint_ids]
    limits = model.jnt_range[joint_ids]
    bank = np.zeros((len(FALL_CASES), samples_per_case, 5 + len(joint_names)))
    rolls = (math.pi / 2, -math.pi / 2, math.pi, 0.0, 0.65, 0.0)
    for case_id, case in enumerate(FALL_CASES):
        for sample in range(samples_per_case):
            joints = default_joint_pos.copy()
            roll = rolls[case_id]
            pitch = 0.0
            if case != "standing":
                roll += rng.uniform(-0.12, 0.12)
                pitch = rng.uniform(-0.12, 0.12)
                joints += rng.uniform(-joint_noise, joint_noise, len(joint_names))
            if side_roll_range is not None and case in ("left_side", "right_side"):
                roll = rng.uniform(*side_roll_range) * (
                    1 if case == "left_side" else -1
                )
            if back_roll_range is not None and case == "back":
                roll = rng.uniform(*back_roll_range) * rng.choice((-1, 1))
            if case == "semi_fallen":
                roll *= rng.choice((-1.0, 1.0))
                pitch = rng.uniform(-0.5, 0.5)
            folded = (
                folded_probability > 0
                and case in ("left_side", "right_side", "back")
                and (rng.random() < folded_probability)
            )
            if case == "belly" or folded:
                # Fold the knees and splay the legs so this is self-standing
                # practice, rather than another already-standing reset.
                for j, name in enumerate(joint_names):
                    if "thigh" in name:
                        joints[j] = rng.uniform(1.60, 1.90)
                    elif "shank" in name:
                        joints[j] = rng.uniform(-2.38, -2.28)
                    else:
                        joints[j] = 0.6 if name.startswith(("FL", "RL")) else -0.6
            if folded:
                joints += rng.uniform(-joint_noise, joint_noise, len(joint_names))
            joints = np.clip(joints, limits[:, 0] + 0.02, limits[:, 1] - 0.02)
            cr, sr = math.cos(roll / 2), math.sin(roll / 2)
            cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
            quat = np.array([cr * cp, sr * cp, cr * sp, -sr * sp])
            data.qpos[:] = model.qpos0
            data.qpos[root : root + 3] = 0.0
            data.qpos[root + 3 : root + 7] = quat
            data.qpos[addresses] = joints
            mujoco.mj_kinematics(model, data)
            height = -collision_bottoms(model, data, prefix).min() + clearance
            bank[case_id, sample] = np.concatenate(([height], quat, joints))
    return bank


class StableRecoveryMetric(ManagerTermBase):
    """Observe sustained recovery without ending an episode or adding reward."""

    def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        duration = float(cfg.params.get("hold_duration_s", 0.8))
        if duration <= 0:
            raise ValueError("hold_duration_s must be positive")
        self._required_steps = max(1, math.ceil(duration / env.step_dt))
        self._stable_steps = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._stable_steps[slice(None) if env_ids is None else env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        hold_duration_s: float = 0.8,
        fallen_only: bool = False,
        **condition_params,
    ) -> torch.Tensor:
        del hold_duration_s
        stable = stable_recovery_mask(env, **condition_params)
        self._stable_steps = torch.where(stable, self._stable_steps + 1, 0)
        result = self._stable_steps.ge(self._required_steps)
        if fallen_only:
            result &= env.extras["frnet_recovery_mask"]
        return result.float()

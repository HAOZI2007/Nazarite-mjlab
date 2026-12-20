from __future__ import annotations

import math
import numpy as np
import torch


from typing import TYPE_CHECKING

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_apply_yaw
from mjlab.utils.lab_api.string import resolve_matching_names_values

from nazarite.tools.terrains.terrains import is_terrain_type

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _zero_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return a zero reward value for every environment."""
    return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)


def _get_contact_sensor(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> ContactSensor | None:
    """Return a named contact sensor when it exists in the scene."""
    try:
        sensor = env.scene[sensor_name]
    except KeyError:
        return None
    return sensor if isinstance(sensor, ContactSensor) else None

def _get_velocity_command(
    env: ManagerBasedRlEnv,
    command_name: str,
) -> torch.Tensor:
    """Read the configured body-frame velocity command."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command {command_name!r} is not available."
    return command

def _get_base_height(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    sensor_name: str | None = None,
) -> torch.Tensor:
    """Return the robot base height above the local terrain."""
    asset: Entity = env.scene[asset_cfg.name]

    if sensor_name is None:
        return asset.data.root_link_pos_w[:, 2]

    sensor = env.scene[sensor_name]
    assert isinstance(sensor, TerrainHeightSensor), (
        f"{sensor_name!r} must be a TerrainHeightSensor, "
        f"got {type(sensor).__name__}"
    )

    heights = sensor.data.heights

    # reduction="mean" 时通常是 [B, F]
    if heights.ndim == 2:
        return heights.mean(dim=1)

    # reduction="none" 时通常是 [B, F, N]
    if heights.ndim == 3:
        return heights.mean(dim=(-1, -2))

    raise ValueError(f"Unexpected terrain height shape: {tuple(heights.shape)}")

def _clamp_finite_max(values: torch.Tensor, maximum: float) -> torch.Tensor:
    """Cap finite values while preserving NaN/Inf for the environment safety check."""
    return torch.where(torch.isfinite(values), torch.clamp_max(values, maximum), values)

def track_lin_vel_xy_exp(
        env: ManagerBasedRlEnv,
        std: float,
        command_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    error = torch.sum(
        torch.square(_get_velocity_command(env,command_name)[:,:2] 
                     - asset.data.root_link_lin_vel_b[:, :2]),
        dim=1,
    )

    return torch.exp(-error / std**2)

def track_ang_vel_z_exp(
        env: ManagerBasedRlEnv,
        std: float,
        command_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    error = torch.square(
        _get_velocity_command(env, command_name)[:, 2]
        - asset.data.root_link_ang_vel_b[:,2])
    return torch.exp(-error / std**2)

def joint_pos_penalty_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "twist",
    stand_still_scale: float = 10.0,
    stand_cmd_idxs: tuple[int, ...] = (0, 1, 2),
    command_threshold: float = 1.0e-3,
    flat_multiplier: float = 2.0,
) -> torch.Tensor:
    """惩罚关节偏离默认姿态，静止时加重，平地上再加重。"""
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos

    if default_joint_pos is None:
        return torch.zeros(
            env.num_envs, dtype=torch.float32, device=env.device
        )

    joint_ids = asset_cfg.joint_ids
    deviation = (
        asset.data.joint_pos[:, joint_ids]
        - default_joint_pos[:, joint_ids]
    )
    penalty = torch.sum(torch.abs(deviation), dim=1)

    command = _get_velocity_command(env, command_name)
    stand_still = torch.all(
        command[:, stand_cmd_idxs].abs() <= command_threshold,
        dim=1,
    )
    penalty = torch.where(
        stand_still,
        penalty * stand_still_scale,
        penalty,
    )

    flat_mask = is_terrain_type(env, "flat")
    return torch.where(
        flat_mask,
        penalty * flat_multiplier,
        penalty,
    )

def joint_pos_limits(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  """Penalize joint positions if they cross the soft limits."""
  asset: Entity = env.scene[asset_cfg.name]
  soft_joint_pos_limits = asset.data.soft_joint_pos_limits
  assert soft_joint_pos_limits is not None
  out_of_limits = -(
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
  ).clip(max=0.0)
  out_of_limits += (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
  ).clip(min=0.0)
  return torch.sum(out_of_limits, dim=1)

def joint_power(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize absolute mechanical power at the selected joints."""
    asset: Entity = env.scene[asset_cfg.name]
    joint_velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
    actuator_force = asset.data.actuator_force[:, asset_cfg.actuator_ids]

    if joint_velocity.shape[-1] != actuator_force.shape[-1]:
        raise ValueError(
            "joint_vel and actuator_force must select the same number of entries."
        )

    return torch.sum(
        torch.abs(joint_velocity * actuator_force),
        dim=1,
    )

def joint_acc_l2(
  env: ManagerBasedRlEnv,max_penalty: float,asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  """Penalize joint accelerations on the articulation using L2 squared kernel."""
  asset: Entity = env.scene[asset_cfg.name]
  penalty = torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)
  return _clamp_finite_max(penalty,max_penalty)


def joint_torques_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  """Penalize joint torques applied on the articulation using L2 squared kernel."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(
    torch.square(asset.data.actuator_force[:, asset_cfg.actuator_ids]), dim=1
  )

def base_height_l2(
    env: ManagerBasedRlEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_name: str | None = None,
) -> torch.Tensor:
    """Penalize deviation from a fixed target height above the ground."""
    base_height = _get_base_height(env, asset_cfg, sensor_name)
    return torch.square(base_height - target_height)

def action_rate_l2(env: ManagerBasedRlEnv,max_penalty: float) -> torch.Tensor:
  """Penalize the rate of change of the actions using L2 squared kernel.

  Operates on raw policy output (before per-term scale/offset).
  """
  penalty = torch.sum(
    torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
  )
  return _clamp_finite_max(penalty,max_penalty)

def action_acc_l2(env: ManagerBasedRlEnv,max_penalty: float) -> torch.Tensor:
  """Penalize the acceleration of the actions using L2 squared kernel.

  Operates on raw policy output (before per-term scale/offset).
  """
  action_acc = (
    env.action_manager.action
    - 2 * env.action_manager.prev_action
    + env.action_manager.prev_prev_action
  )
  penalty = torch.sum(torch.square(action_acc), dim=1)
  return _clamp_finite_max(penalty,max_penalty)

def lin_vel_z_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base linear velocity along the z-axis."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base angular velocity around the x- and y-axes."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)

def undesired_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float,
) -> torch.Tensor:
    """惩罚指定传感器监测到的过大接触力。"""
    sensor = _get_contact_sensor(env, sensor_name)
    if sensor is None:
        return _zero_reward(env)

    data = sensor.data
    if data.force_history is not None:
        force_norm = torch.linalg.vector_norm(data.force_history, dim=-1)
        # [环境数, 接触槽数, 历史长度] -> [环境数, 接触槽数]
        hit = force_norm.amax(dim=2) > threshold
    elif data.force is not None:
        hit = torch.linalg.vector_norm(data.force, dim=-1) > threshold
    else:
        return _zero_reward(env)

    return hit.sum(dim=1).to(torch.float32)


def feet_regulation(
    env: ManagerBasedRlEnv,
    base_height_target: float,
    asset_cfg: SceneEntityCfg,
    sensor_name: str | None = None,
) -> torch.Tensor:
    """惩罚脚靠近地面时的快速水平运动。"""
    if base_height_target <= 0.0:
        raise ValueError("base_height_target must be positive.")

    asset: Entity = env.scene[asset_cfg.name]
    feet_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
    feet_vel_xy_w = asset.data.body_link_lin_vel_w[
        :, asset_cfg.body_ids, :2
    ]
    base_pos_w = asset.data.root_link_pos_w.unsqueeze(1)

    base_height = _get_base_height(env, asset_cfg, sensor_name)

    gravity_w = torch.as_tensor(
        env.sim.cfg.mujoco.gravity,
        device=env.device,
        dtype=feet_pos_w.dtype,
    )
    down_w = gravity_w / torch.linalg.vector_norm(gravity_w).clamp_min(1.0e-6)

    feet_from_base_w = feet_pos_w - base_pos_w
    feet_to_base_height = torch.sum(
        feet_from_base_w * down_w.view(1, 1, 3),
        dim=-1,
    )
    feet_height = torch.clamp(
        base_height.unsqueeze(1) - feet_to_base_height,
        min=0.0,
    )

    height_scale = 0.025 * base_height_target
    horizontal_speed_sq = torch.sum(torch.square(feet_vel_xy_w), dim=-1)
    penalty = horizontal_speed_sq * torch.exp(-feet_height / height_scale)

    return torch.sum(penalty, dim=1)

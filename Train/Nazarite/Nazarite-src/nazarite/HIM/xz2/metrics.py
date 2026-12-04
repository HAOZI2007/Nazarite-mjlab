"""XZ2-local joint diagnostics, copied from the XZ1 HIM recipe."""

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from nazarite.mdp.shared.rewards import _SAFE_STATE_LIMIT, _safe_tensor


def xz2_joint_action_abs(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Mean absolute raw policy action for selected XZ2 joints."""
    action = _safe_tensor(
        env.action_manager.action[:, asset_cfg.joint_ids], _SAFE_STATE_LIMIT
    )
    return torch.mean(torch.abs(action), dim=1)


def xz2_joint_target_error(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Mean absolute position-target tracking error for selected joints."""
    asset: Entity = env.scene[asset_cfg.name]
    error = (
        asset.data.joint_pos_target[:, asset_cfg.joint_ids]
        - asset.data.joint_pos[:, asset_cfg.joint_ids]
    )
    return torch.mean(torch.abs(_safe_tensor(error, _SAFE_STATE_LIMIT)), dim=1)


def xz2_joint_torque_ratio(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    effort_limit: float = 31.7,
) -> torch.Tensor:
    """Maximum absolute joint-space actuator force divided by the torque limit."""
    asset: Entity = env.scene[asset_cfg.name]
    torque = _safe_tensor(
        asset.data.qfrc_actuator[:, asset_cfg.joint_ids], _SAFE_STATE_LIMIT
    )
    ratio = torch.abs(torque) / max(float(effort_limit), 1.0e-6)
    return torch.amax(ratio, dim=1).clamp_min(0.0)


def xz2_joint_limit_proximity(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Return 0 at the center of the soft range and 1 at either soft limit."""
    asset: Entity = env.scene[asset_cfg.name]
    limits = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    position = asset.data.joint_pos[:, asset_cfg.joint_ids]
    lower, upper = limits[..., 0], limits[..., 1]
    span = (upper - lower).clamp_min(1.0e-6)
    distance_ratio = torch.minimum((position - lower) / span, (upper - position) / span)
    return (1.0 - 2.0 * distance_ratio).clamp(0.0, 1.0).amax(dim=1)

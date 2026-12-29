# Copyright (c) 2026-2027 zh
"""内容：声明 PROOF 二阶段地形族、机身出生位姿及乘法关节重置。"""

import torch

from mjlab.envs.mdp.events import _sample_se3_range, resolve_env_ids
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

PARKOUR_FAMILIES = (
    "stairs_30",
    "stairs_30_inv",
    "slope",
    "slope_inv",
    "discrete",
    "stairs_30_straight",
    "stairs_30_inv_straight",
    "hurdle",
    "gap",
    "climb",
    "stairs_inv_high_straight",
    "stepping_stones",
)
SPECIAL_FAMILIES = (
    "gap",
    "climb",
    "hurdle",
    "stairs_inv_high_straight",
    "stepping_stones",
)
FORWARD_FAMILIES = (*SPECIAL_FAMILIES, "stairs_30_straight", "stairs_30_inv_straight")
EDGE_FAMILIES = ("gap", "climb", "stairs_inv_high_straight")


class ResetParkourRoot:
    """沿用 MjLab 的浮动基座采样，仅让梅花桩上的机身对准两列之间的中线。"""

    def __init__(self, cfg, env):
        self.stone_columns = torch.tensor(
            [name == "stepping_stones" for name in cfg.params["family_names"]],
            device=env.device,
        )

    def __call__(self, env, env_ids, pose_range, velocity_range, family_names):
        env_ids = resolve_env_ids(env, env_ids)
        robot = env.scene["robot"]
        stones = self.stone_columns[env.scene.terrain.terrain_types[env_ids]]
        shape = (len(env_ids), 6)
        pose = _sample_se3_range(pose_range, shape, env.device)
        pose[:, 1].masked_fill_(stones, 0.0)
        pose[:, 5].masked_fill_(stones, 0.0)
        state = robot.data.default_root_state[env_ids]
        state[:, :3] = state[:, :3] + pose[:, :3] + env.scene.env_origins[env_ids]
        state[:, 3:7] = quat_mul(
            state[:, 3:7], quat_from_euler_xyz(*pose[:, 3:].unbind(-1))
        )
        state[:, 7:] += _sample_se3_range(velocity_range, shape, env.device)
        robot.write_root_state_to_sim(state, env_ids=env_ids)


def reset_parkour_joints(env, env_ids, scale_range, asset_cfg):
    """沿用上游默认角乘均匀比例、软关节限位及零速度重置。"""
    env_ids = resolve_env_ids(env, env_ids)
    robot = env.scene[asset_cfg.name]
    position = robot.data.default_joint_pos[env_ids][:, asset_cfg.joint_ids].clone()
    position *= torch.empty_like(position).uniform_(*scale_range)
    limits = robot.data.soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
    position = position.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(
        position,
        torch.zeros_like(position),
        joint_ids=asset_cfg.joint_ids,
        env_ids=env_ids,
    )

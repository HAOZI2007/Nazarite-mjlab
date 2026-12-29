# Copyright (c) 2026-2027 zh
"""内容：复用PROOF普通地形奖励与main的机身倾斜、站立关节速度、足端滑移项，返回奖励率。"""

import math

import torch

from .reference_state import (
    ANGULAR_BODY,
    COMPUTED_TORQUE,
    CONTACT_FOUND,
    FOOT_HISTORY_CONTACT,
    FOOT_VELOCITY_XY,
    GRAVITY,
    JOINT_ACCELERATION,
    JOINT_OFFSET,
    JOINT_TORQUE,
    JOINT_VELOCITY,
    SHANK_CONTACT_EVENT,
    STUMBLE_EVENT,
)
from .state_spec import (
    CONTEXT_TERRAIN_FAMILY,
    ELAPSED_TIME,
    FIRST_CONTACT,
    LAST_AIR_TIME,
    LAST_CONTACT_TIME,
    PREVIOUS_ACTION,
    PREVIOUS_PREVIOUS_ACTION,
)


def reference_reward_terms(task, state, action, next_state, failure):
    """以当前决策命令评价步进后的状态；真实采集与想象沿用同一评分。"""
    if task.parkour:
        generalized = task.generalized_state(next_state)
        points, velocities = task.kinematics.foot_volume_points(
            *generalized, task.volume_offsets
        )
        kinematics = (generalized[1], points, velocities)
    else:
        kinematics = ()
    return reference_reward_terms_from_kinematics(
        task, state, action, next_state, failure, kinematics
    )


def reference_reward_terms_from_kinematics(
    task, state, action, next_state, failure, kinematics
):
    """奖励公式共用；想象传入同一步已算好的足体积与速度。"""
    cfg = task.cfg.reward
    physical = next_state.physical
    body_velocity = task.body_linear_velocity(next_state)
    angular_velocity = physical[:, ANGULAR_BODY]
    straight = (state.command[:, 2].abs() < cfg.straight_yaw_command_threshold).float()
    joint_offset = physical[:, JOINT_OFFSET]
    joint = joint_offset + task.default_joint_pos
    lower, upper = task.joint_limits.unbind(-1)
    moving = (state.command[:, :2].square().sum(-1) > cfg.command_threshold**2) | (
        state.command[:, 2].abs() > cfg.command_threshold
    )
    command_magnitude = state.command[:, :2].norm(dim=-1) + state.command[:, 2].abs()
    standing = command_magnitude <= cfg.stand_still_command_threshold
    foot_velocity = physical[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2)
    foot_speed = foot_velocity.norm(dim=-1)
    foot_speed_squared = foot_velocity.square().sum(-1)
    # 先按来源裁剪限幅前PD力矩，再按实际执行器逐关节软／硬阈值追加惩罚。
    torque = physical[:, COMPUTED_TORQUE].abs().clamp(max=cfg.torque_clip)
    torque_squared = torque.square()
    soft_excess = (
        torque - cfg.torque_soft_factor * task.torque_limit_nominal
    ).clamp_min(0)
    at_hard_limit = torque >= cfg.torque_hard_factor * task.torque_limit_nominal
    torque_penalty = (
        torque_squared
        + cfg.torque_over_soft_scale * soft_excess.square()
        + cfg.torque_over_hard_scale * torque_squared * at_hard_limit
    )
    last_air_time = next_state.memory[:, LAST_AIR_TIME]
    last_contact_time = next_state.memory[:, LAST_CONTACT_TIME]
    # LocoLab在新回合前两个控制步屏蔽二阶动作差分。
    smoothness_active = torch.round(next_state.memory[:, ELAPSED_TIME] / task.dt) >= 3
    failure = failure.float()
    tracked_velocity = body_velocity[:, :2]
    if task.parkour:
        family_ids = state.context[:, CONTEXT_TERRAIN_FAMILY].long()
        special = task.special_family[family_ids]
        tracked_x = torch.where(
            special,
            torch.minimum(body_velocity[:, 0], state.command[:, 0] + 0.1),
            body_velocity[:, 0],
        )
        tracked_velocity = torch.stack((tracked_x, body_velocity[:, 1]), -1)
    terms = {
        "track_lin_vel_xy_exp": torch.exp(
            -(tracked_velocity - state.command[:, :2]).square().sum(-1)
            / cfg.tracking_linear_variance
        ),
        "track_ang_vel_z_exp": torch.exp(
            -(angular_velocity[:, 2] - state.command[:, 2]).square()
            / cfg.tracking_angular_variance
        ),
        "straight_yaw_huber": (
            torch.sqrt(
                angular_velocity[:, 2].square() + cfg.straight_yaw_huber_delta**2
            )
            - cfg.straight_yaw_huber_delta
        )
        * straight,
        "lin_vel_z_l2": body_velocity[:, 2].square(),
        "ang_vel_xy_l2": angular_velocity[:, :2].square().sum(-1),
        "body_orientation_l2": physical[:, GRAVITY][:, :2].square().sum(-1),
        "stand_still": joint_offset.square().sum(-1) * standing,
        "stand_still_joint_vel_l2": physical[:, JOINT_VELOCITY].square().sum(-1)
        * standing,
        "foot_slip": (foot_speed_squared * physical[:, CONTACT_FOUND]).sum(-1)
        * (command_magnitude > cfg.foot_slip_command_threshold),
        "joint_hip_deviation_l2": joint_offset[:, ::3].square().sum(-1),
        "joint_deviation_l2": joint_offset.square().sum(-1),
        "joint_acc_l2": physical[:, JOINT_ACCELERATION].square().sum(-1),
        "joint_torques_l2_soft_limit": torque_penalty.sum(-1),
        "joint_power_l1": (physical[:, JOINT_TORQUE] * physical[:, JOINT_VELOCITY])
        .abs()
        .sum(-1),
        "joint_pos_limits": (
            (lower - joint).clamp_min(0) + (joint - upper).clamp_min(0)
        ).sum(-1),
        "action_rate_l2": (action - state.memory[:, PREVIOUS_ACTION]).square().sum(-1),
        "action_smoothness_l2": (
            action
            - 2 * state.memory[:, PREVIOUS_ACTION]
            + state.memory[:, PREVIOUS_PREVIOUS_ACTION]
        )
        .square()
        .sum(-1)
        * smoothness_active,
        "undesired_contacts": physical[:, SHANK_CONTACT_EVENT].sum(-1),
        "feet_air_time": (
            (last_air_time - cfg.feet_air_time_threshold)
            * next_state.memory[:, FIRST_CONTACT]
        ).sum(-1)
        * moving,
        # ae910b8的where在parkour分支返回零，普通地形实际保留此项；方差沿用默认无偏估计。
        "feet_air_time_variance": (
            last_air_time.clamp(max=cfg.contact_time_variance_clip).var(dim=-1)
            + last_contact_time.clamp(max=cfg.contact_time_variance_clip).var(dim=-1)
        )
        * moving,
        "feet_stumble": physical[:, STUMBLE_EVENT].squeeze(-1),
        "feet_slide": (foot_speed * physical[:, FOOT_HISTORY_CONTACT]).sum(-1),
        "is_alive": 1 - failure,
        "termination_penalty": failure,
    }
    if task.parkour:
        v_xy_squared = body_velocity[:, :2].square().sum(-1)
        settled = (
            ~moving
            * torch.exp(-v_xy_squared / cfg.stand_still_settled_speed**2).detach()
        )
        # 姿态与动作惩罚随减速增强，门控不向速度反传；线速度项立即制动。
        terms["stand_still"] = joint_offset.square().sum(-1) * settled
        terms["stand_still_joint_vel_l2"] = (
            physical[:, JOINT_VELOCITY].square().sum(-1) * settled
        )
        terms["stand_still_action_rate_l2"] = terms["action_rate_l2"] * settled
        terms["stand_still_air_feet"] = (1.0 - physical[:, CONTACT_FOUND]).sum(
            -1
        ) * settled
        terms["stand_still_orientation_l2"] = terms["body_orientation_l2"] * settled
        terms["stand_still_lin_vel_huber"] = (
            torch.sqrt(v_xy_squared + cfg.stand_still_lin_vel_huber_delta**2)
            - cfg.stand_still_lin_vel_huber_delta
        ) * ~moving
        for name in ("body_orientation_l2", "foot_slip"):
            del terms[name]
        terms["feet_air_time_variance"] = torch.where(
            special, 0.0, terms["feet_air_time_variance"]
        )
        terms["stuck"] = (
            (state.command[:, :2].norm(dim=-1) > 0.1)
            & (body_velocity[:, :2].norm(dim=-1) < 0.1)
        ).float()
        rotation, points, velocities = kinematics
        terms["cheat"] = (
            (rotation[:, 1, 0].abs() > rotation[:, 0, 0] * math.tan(0.8)) & special
        ).float()
        penetration = (
            task.surface.edge_depth(points) * (velocities.norm(dim=-1) + 1e-6)
        ).sum(-1)
        terms["volume_points_penetration"] = penetration * task.edge_family[family_ids]
    return terms

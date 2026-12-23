# Copyright (c) 2026-2027 zh
"""内容：实现 quadruped_supermimic-main 的非步态奖励项。"""

import torch

from .reference_state import (
    ANGULAR_BODY,
    ANGULAR_MOMENTUM,
    CONTACT_FOUND,
    FOOT_CONTACT_FORCE,
    FOOT_VELOCITY_XY,
    GRAVITY,
    JOINT_ACCELERATION,
    JOINT_OFFSET,
    JOINT_TORQUE,
    JOINT_VELOCITY,
    LEG_CONTACT_FORCE,
    body_vertical_velocity,
)
from .state_spec import (
    CONTACT,
    CONTACT_TIME,
    CONTEXT_FLAT_TERRAIN,
    PREVIOUS_ACTION,
    PREVIOUS_PREVIOUS_ACTION,
)


def reference_reward_terms(task, state, action, next_state, failure):
    """以起点命令评价终点状态，供真实转移与世界模型想象共用。"""
    cfg = task.cfg.reward
    physical = next_state.physical
    command = state.command
    velocity = task.tracking_velocity(next_state)
    joint_position = physical[:, JOINT_OFFSET] + task.default_joint_pos
    lower, upper = task.joint_limits.unbind(-1)
    previous = state.memory[:, PREVIOUS_ACTION]
    previous_previous = state.memory[:, PREVIOUS_PREVIOUS_ACTION]
    command_magnitude = command[:, :2].norm(dim=-1) + command[:, 2].abs()
    flat_terrain = state.context[:, CONTEXT_FLAT_TERRAIN].bool()

    terms = {
        "track_linear_velocity": torch.exp(
            -(velocity[:, :2] - command[:, :2]).square().sum(-1)
            / cfg.tracking_linear_variance
        ),
        "track_angular_velocity": torch.exp(
            -(velocity[:, 2] - command[:, 2]).square()
            / cfg.tracking_angular_variance
        ),
        "is_terminated": failure.float(),
        "action_rate_l2": (action - previous).square().sum(-1),
        "joint_pos_limits": (
            (lower - joint_position).clamp_min(0)
            + (joint_position - upper).clamp_min(0)
        ).sum(-1),
        "body_ang_vel": physical[:, ANGULAR_BODY][:, :2].square().sum(-1),
        "lin_vel_z": body_vertical_velocity(physical).square(),
        "body_orientation_l2": physical[:, GRAVITY][:, :2].square().sum(-1),
        "smoothness": (
            action - 2 * previous + previous_previous
        ).square().sum(-1),
        "joint_acc_l2": physical[:, JOINT_ACCELERATION].square().sum(-1),
        "joint_power": (
            physical[:, JOINT_VELOCITY] * physical[:, JOINT_TORQUE]
        ).abs().sum(-1),
        "joint_torques_l2": physical[:, JOINT_TORQUE].square().sum(-1),
        "angular_momentum": physical[:, ANGULAR_MOMENTUM].square().sum(-1),
    }

    foot_speed_squared = (
        physical[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2).square().sum(-1)
    )
    terms["foot_slip"] = (
        foot_speed_squared * physical[:, CONTACT_FOUND]
    ).sum(-1) * (command_magnitude > cfg.foot_slip_command_threshold)

    force = physical[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)
    terms["stumble"] = (
        (
            force[..., :2].norm(dim=-1)
            > cfg.stumble_ratio * force[..., 2].abs()
        )
        .any(dim=1)
        .float()
    )
    terms["leg_collision"] = (
        physical[:, LEG_CONTACT_FORCE] > cfg.leg_collision_force_threshold
    ).any(dim=-1).float()

    contact = next_state.memory[:, CONTACT]
    contact_time = next_state.memory[:, CONTACT_TIME] / contact.clamp_min(1e-6)
    first_contact = (contact_time > 0) & (contact_time < task.dt + 1e-6)
    terms["soft_landing"] = (
        (force.norm(dim=-1) * first_contact * contact).sum(-1)
        * (command_magnitude > cfg.soft_landing_command_threshold)
    )

    hip_position_error = physical[:, JOINT_OFFSET][:, ::3].abs().sum(-1)
    hip_standing = (
        (command[:, 1:3].norm(dim=-1) < cfg.hip_pos_stand_command_threshold)
        & flat_terrain
    )
    terms["hip_pos_penalty_l1"] = torch.where(
        hip_standing,
        cfg.hip_pos_stand_still_scale * hip_position_error,
        hip_position_error,
    )

    leg_position_offset = physical[:, JOINT_OFFSET]
    leg_position_error = (
        leg_position_offset[:, 1::3].abs().sum(-1)
        + leg_position_offset[:, 2::3].abs().sum(-1)
    )
    joint_standing = (
        command.norm(dim=-1) < cfg.joint_pos_stand_command_threshold
    ) & flat_terrain
    terms["joint_pos_penalty_l1"] = torch.where(
        joint_standing,
        cfg.joint_pos_stand_still_scale * leg_position_error,
        leg_position_error,
    )
    return terms

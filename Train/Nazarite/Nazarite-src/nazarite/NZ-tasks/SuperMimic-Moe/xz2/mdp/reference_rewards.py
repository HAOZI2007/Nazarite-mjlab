"""Differentiable Go2 CTS-MoE reward terms for real and imagined XZ2 states."""

import torch

from .reference_state import (
    ANGULAR_BODY,
    CONTACT_FOUND,
    FEET,
    FOOT_CONTACT_FORCE,
    FOOT_VELOCITY_XY,
    JOINT_ACCELERATION,
    JOINT_OFFSET,
    JOINT_TORQUE,
    JOINT_VELOCITY,
    LEG_CONTACT_FORCE,
    SELF_COLLISION_FORCE,
    body_vertical_velocity,
)
from .state_spec import (
    CONTEXT_FLAT_TERRAIN,
    PREVIOUS_ACTION,
    PREVIOUS_PREVIOUS_ACTION,
)


def reference_reward_terms(task, state, action, next_state, failure):
    """Apply the common/mdp reward definitions to predicted or simulated tensors."""
    del failure  # This CTS-MoE mixed-task preset has no failure reward term.
    cfg = task.cfg.reward
    physical = next_state.physical
    command = state.command
    velocity = task.tracking_velocity(next_state)
    joint_position = physical[:, JOINT_OFFSET] + task.default_joint_pos
    lower, upper = task.joint_limits.unbind(-1)
    previous = state.memory[:, PREVIOUS_ACTION]
    previous_previous = state.memory[:, PREVIOUS_PREVIOUS_ACTION]

    linear_error = (velocity[:, :2] - command[:, :2]).square().sum(-1)
    angular_error = (velocity[:, 2] - command[:, 2]).square()
    joint_acc = physical[:, JOINT_ACCELERATION]
    joint_torque = physical[:, JOINT_TORQUE]
    joint_velocity = physical[:, JOINT_VELOCITY]
    flat = state.context[:, CONTEXT_FLAT_TERRAIN] > 0.5

    action_rate = (
        (action - previous).square().sum(-1).clamp_max(cfg.action_rate_max_penalty)
    )
    action_acc = action - 2.0 * previous + previous_previous
    smooth_mask = (previous != 0) & (previous_previous != 0)
    action_smoothness = (
        (action_acc.square() * smooth_mask)
        .sum(-1)
        .clamp_max(cfg.action_smoothness_max_penalty)
    )

    joint_limit_penalty = (
        (lower - joint_position).clamp_min(0) + (joint_position - upper).clamp_min(0)
    ).sum(-1)
    leg_contact_force = physical[:, LEG_CONTACT_FORCE]
    self_collision_force = physical[:, SELF_COLLISION_FORCE].squeeze(-1)
    active_command = (
        torch.linalg.vector_norm(command, dim=-1) > cfg.foot_command_threshold
    )

    base_height = task.base_height_above_scan(next_state)
    feet_relative = physical[:, FEET].reshape(-1, 4, 3)
    feet_height = (base_height[:, None] + feet_relative[..., 2]).clamp_min(0)
    feet_speed_squared = (
        physical[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2).square().sum(-1)
    )
    feet_regulation = (
        feet_speed_squared * torch.exp(-feet_height / (0.025 * cfg.base_height_target))
    ).sum(-1)

    stand_hip = torch.linalg.vector_norm(command[:, 1:3], dim=-1) < 1.0e-3
    stand_all = torch.linalg.vector_norm(command, dim=-1) < 1.0e-3
    standing_error = physical[:, JOINT_OFFSET] - task.stance_offset
    joint_error = torch.where(
        (stand_all & flat)[:, None], standing_error, physical[:, JOINT_OFFSET]
    )
    hip_scale = torch.where(stand_hip & flat, 10.0, 1.0)
    joint_scale = torch.where(stand_all & flat, 10.0, 1.0)
    hip_penalty = joint_error[:, ::3].abs().sum(-1) * hip_scale
    non_hip = joint_error.reshape(-1, 4, 3)[..., 1:].reshape(-1, 8)
    joint_penalty = non_hip.abs().sum(-1) * joint_scale

    foot_contact = physical[:, CONTACT_FOUND]
    foot_force = physical[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)
    foot_slip = (
        feet_speed_squared * (foot_contact > 0.5).to(feet_speed_squared.dtype)
    ).sum(-1) * active_command
    previous_contact = state.memory[:, 17:21]
    current_contact = next_state.memory[:, 17:21]
    contact_rise = (current_contact - previous_contact).clamp_min(0.0)
    soft_landing = (
        torch.linalg.vector_norm(foot_force, dim=-1) * contact_rise
    ).sum(-1) * active_command
    horizontal_force = torch.linalg.vector_norm(foot_force[..., :2], dim=-1)
    vertical_force = foot_force[..., 2].abs()
    feet_stumble = (
        (
            horizontal_force
            > cfg.foot_stumble_horizontal_ratio * vertical_force.clamp_min(1.0)
        )
        .any(dim=-1)
        .to(physical.dtype)
    ) * active_command
    body_orientation = physical[:, 1:3].square().sum(-1)
    leg_collision = (
        (leg_contact_force > cfg.leg_collision_force_threshold)
        .any(dim=-1)
        .to(physical.dtype)
    )
    self_collision = (
        self_collision_force > cfg.self_collision_force_threshold
    ).to(physical.dtype)

    return {
        "track_linear_velocity": torch.exp(-linear_error / cfg.tracking_linear_std**2),
        "track_angular_velocity": torch.exp(
            -angular_error / cfg.tracking_angular_std**2
        ),
        "lin_vel_z": body_vertical_velocity(physical).square(),
        "body_ang_vel": physical[:, ANGULAR_BODY][:, :2].square().sum(-1),
        "joint_acc_l2": joint_acc.square().sum(-1).clamp_max(cfg.joint_acc_max_penalty),
        "joint_power": (joint_velocity * joint_torque).abs().sum(-1),
        "joint_torques_l2": joint_torque.square().sum(-1),
        "base_height_l2": (base_height - cfg.base_height_target).square(),
        "action_rate_l2": action_rate,
        "action_smoothness_l2": action_smoothness,
        "undesired_contacts": (leg_contact_force > cfg.undesired_contact_threshold)
        .float()
        .sum(-1),
        "joint_pos_limits": joint_limit_penalty,
        "feet_regulation": feet_regulation,
        "hip_pos_penalty_l1": hip_penalty,
        "joint_pos_penalty_l1": joint_penalty,
        "foot_slip": foot_slip,
        "soft_landing": soft_landing,
        "feet_stumble": feet_stumble,
        "body_orientation_l2": body_orientation,
        "leg_collision": leg_collision,
        "self_collision": self_collision,
    }

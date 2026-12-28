# Copyright (c) 2026-2027 zh
"""内容：实现机体系平移、指定HIM及失败终止奖励；返回未乘控制周期的奖励率。"""

import math

import torch

from .gait_rewards import gait_reward_terms, posture_reward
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
    body_planar_velocity,
    body_vertical_velocity,
)
from .state_spec import (
    CONTACT,
    CONTACT_TIME,
    CONTEXT_FLAT_TERRAIN,
    PREVIOUS_ACTION,
    PREVIOUS_PREVIOUS_ACTION,
    STAND_ACTION_VARIANCE,
    STAND_ACTIVE,
    STAND_LOAD_VARIANCE,
    STAND_MEAN,
)


def _stuck_penalty(cfg, cmd_x, progress, flat):
    """只在慢速平地同比缩小卡死阈值和过渡宽度，保持静止时分母有效。"""
    active = cmd_x.abs() > cfg.stuck_command_threshold
    ratio = (
        cfg.flat_stuck_speed_ratio * cmd_x.abs() / cfg.stuck_speed_threshold
    ).clamp_max(1)
    ratio = torch.where(flat & active, ratio, torch.ones_like(ratio))
    threshold = cfg.stuck_speed_threshold * ratio
    return (
        torch.sigmoid((threshold - progress) / (cfg.stuck_temperature * ratio)) * active
    )


def _flat_standing(task, state):
    magnitude = state.command[:, :2].norm(dim=-1) + state.command[:, 2].abs()
    standing = magnitude <= task.cfg.reward.stand_still_command_threshold
    flat = state.context[:, CONTEXT_FLAT_TERRAIN].bool() & task.cfg.flat_walk_enabled
    return magnitude, standing, flat


def _standing_speed(cfg, velocity):
    return (
        velocity[:, :2].norm(dim=-1) + cfg.stand_load_yaw_radius * velocity[:, 2].abs()
    )


def advance_standing_statistics(task, state, action, next_physical):
    """指数加权总体方差。首个有效样本直接初始化，避免带入行走和重置动作。"""
    cfg = task.cfg.reward
    _, standing, flat = _flat_standing(task, state)
    speed = _standing_speed(cfg, task.tracking_velocity(state))
    active = flat & standing & (speed < cfg.stand_load_speed_range[1])
    # 统计原始足力而非份额，四足同步起伏时仍有信号。
    load = next_physical[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)[..., 2].abs()
    sample = torch.cat((action, load / cfg.stand_load_scale_n), -1)
    previous = state.memory[:, STAND_MEAN]
    keep = task.stand_decay * (active & state.memory[:, STAND_ACTIVE].bool()).to(
        action.dtype
    )
    delta = previous - sample
    mean = sample + keep[:, None] * delta
    # V' = d * V + d * (1 - d) * (x - mean)^2。分别对关节和足端取均值。
    changes = delta.square()
    variance = keep[:, None] * (
        state.memory[:, STAND_ACTION_VARIANCE:STAND_ACTIVE]
        + (1 - keep[:, None])
        * torch.stack((changes[:, :12].mean(-1), changes[:, 12:].mean(-1)), -1)
    )
    return torch.cat((mean, variance, active[:, None].to(action.dtype)), -1)


def _standing_load_terms(cfg, force, velocity, flat_standing):
    """四脚按世界系垂向力分配承重。停车时随减速平滑加入约束。"""
    load = force[..., 2].abs()
    # 低于 1 N 的总力不能视作稳定支撑，全离地时两项均取 1。
    share = load / load.sum(-1, keepdim=True).clamp_min(1.0)
    balance = (4 * share - 1).square().mean(-1)
    support = (1 - share / cfg.stand_min_force_ratio).clamp_min(0).square().mean(-1)
    slow, fast = cfg.stand_load_speed_range
    speed = _standing_speed(cfg, velocity)
    # 门控不反传，避免想象策略通过加速来降低承重惩罚。
    t = ((fast - speed.detach()) / (fast - slow)).clamp(0, 1)
    gate = flat_standing * t.square() * (3 - 2 * t)
    return balance * gate, support * gate, gate


def reference_reward_terms(task, state, action, next_state, failure):
    """起点命令评价终点状态；真实与想象共用当前任务的评分。"""
    cfg = task.cfg.reward
    physical = next_state.physical
    velocity = task.tracking_velocity(next_state)
    joint = physical[:, JOINT_OFFSET] + task.default_joint_pos
    lower, upper = task.joint_limits.unbind(-1)
    tilt_rate = physical[:, ANGULAR_BODY][:, :2].square().sum(-1)
    command_magnitude, standing, flat = _flat_standing(task, state)
    foot_speed_squared = physical[:, FOOT_VELOCITY_XY].reshape(-1, 4, 2).square().sum(-1)
    # 起点命令定方向，终点速度保留对想象轨迹的梯度。纯侧移与原地转向不计。
    cmd_x = state.command[:, 0]
    progress = cmd_x.sign() * body_planar_velocity(physical)[:, 0]
    gravity = physical[:, GRAVITY]
    pitch = torch.atan2(gravity[:, 0], gravity[:, 1:].norm(dim=-1).clamp_min(1e-6))
    pitch_error = (pitch.abs() - math.radians(cfg.flat_pitch_tolerance_deg)).clamp_min(0)
    terms = {
        "stuck": _stuck_penalty(cfg, cmd_x, progress, flat),
        "flat_pitch": (pitch_error / math.radians(cfg.flat_pitch_scale_deg)).square() * flat,
        "track_linear_velocity": torch.exp(-(velocity[:, :2] - state.command[:, :2]).square().sum(-1)
                                            / cfg.tracking_linear_variance),
        "track_angular_velocity": torch.exp(-(velocity[:, 2] - state.command[:, 2]).square()
                                             / cfg.tracking_angular_variance),
        "is_terminated": failure.float(),
        "action_rate_l2": (action - state.memory[:, PREVIOUS_ACTION]).square().sum(-1),
        "joint_pos_limits": ((lower - joint).clamp_min(0) + (joint - upper).clamp_min(0)).sum(-1),
        "body_ang_vel": tilt_rate,
        "lin_vel_z": body_vertical_velocity(physical).square(),
        "body_orientation_l2": physical[:, GRAVITY][:, :2].square().sum(-1),
        "smoothness": (action - 2 * state.memory[:, PREVIOUS_ACTION]
                       + state.memory[:, PREVIOUS_PREVIOUS_ACTION]).square().sum(-1),
        "stand_still": physical[:, JOINT_OFFSET].square().sum(-1) * standing,
        "stand_still_joint_vel_l2": physical[:, JOINT_VELOCITY].square().sum(-1) * standing,
        "foot_slip": (foot_speed_squared * physical[:, CONTACT_FOUND]).sum(-1)
                     * (command_magnitude > cfg.foot_slip_command_threshold),
        "joint_acc_l2": physical[:, JOINT_ACCELERATION].square().sum(-1),
    }
    force = physical[:, FOOT_CONTACT_FORCE].reshape(-1, 4, 3)
    terms["stand_load_balance"], terms["stand_foot_support"], gate = _standing_load_terms(
        cfg, force, velocity, flat & standing
    )
    terms["stand_action_variance"] = next_state.memory[:, STAND_ACTION_VARIANCE] * gate
    terms["stand_load_variance"] = next_state.memory[:, STAND_LOAD_VARIANCE] * gate
    terms["stumble"] = (force[..., :2].norm(dim=-1) > cfg.stumble_ratio * force[..., 2].abs()).any(dim=1).float()
    terms["joint_torques_l2"] = physical[:, JOINT_TORQUE].square().sum(-1)
    terms["leg_collision"] = (physical[:, LEG_CONTACT_FORCE] > cfg.leg_collision_force_threshold).any(dim=-1).float()
    terms["angular_momentum"] = physical[:, ANGULAR_MOMENTUM].square().sum(-1)
    terms["hip_pos"] = physical[:, JOINT_OFFSET][:, ::3].square().sum(-1) * (
        (state.command[:, 1].abs() <= cfg.hip_pos_command_threshold)
        & (state.command[:, 2].abs() <= cfg.hip_pos_command_threshold))
    contact = next_state.memory[:, CONTACT]
    # 真实二值接触保持来源公式；想象按已确认方案恢复条件时长并以接触概率加权。
    contact_time = next_state.memory[:, CONTACT_TIME] / contact.clamp_min(1e-6)
    first_contact = (contact_time > 0) & (contact_time < task.dt + 1e-6)
    terms["soft_landing"] = (force.norm(dim=-1) * first_contact * contact).sum(-1) * (
        command_magnitude > cfg.soft_landing_command_threshold)
    terms.update(gait_reward_terms(task, state, next_state))
    pose, flat_walking = posture_reward(task, next_state, command_magnitude, flat)
    if cfg.pose_tracking_gate:
        linear_target = state.command[:, :2].square().sum(-1)
        angular_target = state.command[:, 2].square()
        linear_error = (velocity[:, :2] - state.command[:, :2]).square().sum(-1)
        angular_error = (velocity[:, 2] - state.command[:, 2]).square()
        linear_active = state.command[:, :2].norm(dim=-1) > cfg.stand_still_command_threshold
        angular_active = state.command[:, 2].abs() > cfg.stand_still_command_threshold
        # 未选中的分支仍求值，零目标分母置1，避免想象反传出现非有限梯度。
        linear_denominator = torch.where(linear_active, linear_target, torch.ones_like(linear_target))
        angular_denominator = torch.where(angular_active, angular_target, torch.ones_like(angular_target))
        linear_gate = torch.where(linear_active, (1 - linear_error / linear_denominator).clamp(0, 1),
                                  terms["track_linear_velocity"])
        angular_gate = torch.where(angular_active, (1 - angular_error / angular_denominator).clamp(0, 1),
                                   terms["track_angular_velocity"])
        # 站立保留原姿态分，移动时由起点命令和终点速度共同决定姿态分。
        gate = torch.where(standing, torch.ones_like(linear_gate), linear_gate * angular_gate)
        pose = pose * gate
    terms["pose"] = pose * ~flat_walking
    terms["flat_pose"] = pose * flat_walking
    return terms

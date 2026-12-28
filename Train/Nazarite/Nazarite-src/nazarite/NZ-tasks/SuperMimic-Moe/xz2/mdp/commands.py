# Copyright (c) 2026-2027 zh
"""内容：实现HIM速度采样与heading反馈，真实和想象使用同一命令状态。"""

import torch

from mjlab.utils.lab_api.math import wrap_to_pi

from .state_spec import (
    COMMAND_OVERRIDE,
    COMMAND_TIMER,
    CONTEXT_FLAT_TERRAIN,
    CONTEXT_FORWARD_ONLY_TERRAIN,
    CONTEXT_RANGES,
    FORWARD,
    HEADING_TARGET,
    STANDING,
)


def sample_commands(cfg, context, yaw, *, flat_walk_enabled=True):
    """保留全向采样，并给前向样本和窄障碍地块设置前进命令。"""
    bounds = context[:, CONTEXT_RANGES].reshape(-1, 3, 2)
    random = torch.rand_like(bounds[..., 0])
    command = bounds[..., 0] + random * (bounds[..., 1] - bounds[..., 0])
    heading = cfg.heading_range[0] + torch.rand_like(yaw) * (cfg.heading_range[1] - cfg.heading_range[0])
    draw = torch.rand_like(yaw)
    standing = draw <= cfg.rel_standing_envs
    forward = torch.rand_like(yaw) <= cfg.rel_forward_envs
    forced_forward = context[:, CONTEXT_FORWARD_ONLY_TERRAIN].bool()
    standing &= ~forced_forward
    forward |= forced_forward
    # 定向地块的航向目标为世界 +X，普通直行样本仍保持零偏航角速度。
    heading = torch.where(forced_forward, torch.zeros_like(heading), heading)
    speed = command[:, 0].abs().clamp_min(cfg.ordinary_forward_min_speed)
    speed = torch.where(
        forced_forward,
        torch.empty_like(yaw).uniform_(*cfg.forward_only_speed_range),
        speed,
    )
    if flat_walk_enabled:
        # 共用同一分类随机数，避免站立分支再次稀释两个直行概率。
        flat = context[:, CONTEXT_FLAT_TERRAIN].bool() & ~forced_forward
        slow_end = cfg.rel_standing_envs + cfg.rel_low_speed_envs
        straight_end = slow_end + cfg.rel_flat_forward_envs
        standing = torch.where(flat, draw < cfg.rel_standing_envs, standing)
        forward = torch.where(flat, ~standing & (draw < straight_end), forward)
        lo, hi = cfg.low_speed_range
        normal_lo, normal_hi = cfg.flat_forward_speed_range
        # 直行分支不使用原来的 vx，复用独立的均匀随机数，不改变非平地随机序列。
        flat_speed = torch.where(
            draw < slow_end,
            lo + random[:, 0] * (hi - lo),
            normal_lo + random[:, 0] * (normal_hi - normal_lo),
        )
        speed = torch.where(flat, flat_speed, speed)
    command = torch.stack(
        (
            torch.where(forward, speed, command[:, 0]),
            torch.where(forward, torch.zeros_like(yaw), command[:, 1]),
            torch.where(forward, torch.zeros_like(yaw), command[:, 2]),
        ),
        -1,
    )
    lower, upper = cfg.resampling_time
    timer = lower + (upper - lower) * torch.rand_like(yaw)
    # FORWARD 仅屏蔽普通直行样本的航向反馈。定向越障需保留纠偏。
    return command, timer, heading, standing, forward & ~forced_forward


def heading_command(cfg, command, yaw, heading, standing, forward=None):
    """应用heading反馈；纯前向命令保持横向速度和偏航速度为零。"""
    error = wrap_to_pi(heading - yaw)
    angular = (cfg.heading_control_stiffness * error).clamp(*cfg.initial_ranges[2])
    if forward is not None:
        angular = torch.where(forward, torch.zeros_like(angular), angular)
    result = torch.cat((command[:, :2], angular[:, None]), -1)
    return torch.where(standing[:, None].bool(), torch.zeros_like(result), result)


def advance_commands(cfg, state, physical, dt, *, flat_walk_enabled=True):
    """在终点yaw刷新下一决策命令；固定覆盖命令不受heading重写。"""
    memory = state.memory
    sampled, timer, heading, standing, forward = sample_commands(
        cfg, state.context, physical[:, 72], flat_walk_enabled=flat_walk_enabled
    )
    expired = memory[:, COMMAND_TIMER] - dt <= 0.0
    command = torch.where(expired[:, None], sampled, state.command)
    timer = torch.where(expired, timer, memory[:, COMMAND_TIMER] - dt)
    heading = torch.where(expired, heading, memory[:, HEADING_TARGET])
    standing = torch.where(expired, standing, memory[:, STANDING].bool())
    forward = torch.where(expired, forward, memory[:, FORWARD].bool())
    command = heading_command(
        cfg, command, physical[:, 72], heading, standing, forward
    )
    command = torch.where(memory[:, COMMAND_OVERRIDE, None].bool(), state.command, command)
    return command, timer, heading, standing, forward

# Copyright (c) 2026-2027 zh
"""内容：实现指定HIM接触奖励及其已授权的想象软接触近似。"""

import torch

from .reference_state import JOINT_OFFSET
from .state_spec import AIR_TIME, CONTACT, CONTACT_TIME, ELAPSED_TIME


def gait_phase(state, dt, period):
    """与来源整数episode_length_buf的取余顺序一致，消除浮点累时边界漂移。"""
    steps = torch.round(state.memory[:, ELAPSED_TIME] / dt)
    return torch.remainder(steps, period / dt) / (period / dt)


def gait_reward_terms(task, state, next_state):
    """二值接触严格等于来源；概率接触按逐脚期望匹配及连续计时近似。"""
    cfg = task.cfg.reward.gait
    phase = gait_phase(next_state, task.dt, cfg.period)
    offsets = task.gait_offsets
    desired = ((phase[:, None] + offsets) % 1.0 < cfg.stance_fraction).to(phase.dtype)
    contact = next_state.memory[:, CONTACT]
    active = (state.command[:, :2].norm(dim=-1) + state.command[:, 2].abs() > cfg.command_threshold).to(phase.dtype)
    matches = desired * contact + (1 - desired) * (1 - contact)
    stance_duration = cfg.period * cfg.stance_fraction
    swing_duration = cfg.period * (1 - cfg.stance_fraction)
    # 想象记忆保存概率加权时长，先恢复条件时长；二值真实状态原样保留。
    contact_duration = next_state.memory[:, CONTACT_TIME] / contact.clamp_min(1e-6)
    air_duration = next_state.memory[:, AIR_TIME] / (1 - contact).clamp_min(1e-6)
    stance_score = (1 - (contact_duration / stance_duration - 1).abs()).clamp_min(0)
    swing_score = (1 - (air_duration / swing_duration - 1).abs()).clamp_min(0)
    durations = desired * contact * stance_score + (1 - desired) * (1 - contact) * swing_score
    return {"foot_gait": matches.mean(-1) * active, "feet_air_time": durations.mean(-1) * active}


def posture_reward(task, next_state, magnitude, flat):
    """沿用原速度分段，只对超过站立阈值的平地行走收紧姿态。"""
    cfg = task.cfg.reward.posture
    standing = magnitude < cfg.walking_threshold
    walking = (magnitude >= cfg.walking_threshold) & (magnitude < cfg.running_threshold)
    flat_walking = (
        flat & walking & (magnitude > task.cfg.reward.stand_still_command_threshold)
    )
    std = torch.where(walking[:, None], task.posture_std[1], task.posture_std[2])
    std = torch.where(standing[:, None], task.posture_std[0], std)
    std = torch.where(flat_walking[:, None], task.posture_std[3], std)
    offset = next_state.physical[:, JOINT_OFFSET]
    return torch.exp(-(offset.square() / std.square()).mean(-1)), flat_walking

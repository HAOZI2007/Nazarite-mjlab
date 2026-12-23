# Copyright (c) 2026-2027 zh
"""内容：保持固定HIM速度范围，按XZ2 HIM行走表现升降地形难度。"""

from copy import deepcopy

import numpy as np
import torch

from mjlab.terrains.terrain_entity import _proportional_counts


class CommandCurriculum:
    """只提供固定范围与进度计数，不进行速度课程。"""

    def __init__(self, cfg, families, device="cpu"):
        self.cfg = deepcopy(cfg)
        self.device = torch.device(device)
        self.control_steps = 0
        self.bounds = torch.tensor(self.cfg.initial_ranges, dtype=torch.float32, device=self.device).flatten()
        self.standing_probability = torch.tensor(self.cfg.rel_standing_envs, device=self.device)

    @property
    def iteration(self):
        return self.control_steps

    def parameters(self, family_ids):
        return (self.bounds.expand(family_ids.numel(), -1),
                self.standing_probability.expand(family_ids.numel(), 1))

    def state_dict(self):
        return {"control_steps": self.control_steps}

    def load_state_dict(self, state):
        self.control_steps = state["control_steps"]


class TerrainCurriculum:
    """按HIM的连续成功/失败规则更新地形等级。"""

    def __init__(self, terrain_map, num_envs, max_init_level=0, *, enabled=True, episode_length_s=20.0, device="cpu"):
        self.map = terrain_map
        self.enabled = enabled and not terrain_map.plane
        self.device = torch.device(device)
        self.control_steps = 0
        # MjLab按环境编号连续分列，而非逐环境循环交错分配。
        counts = torch.from_numpy(_proportional_counts(num_envs, np.asarray(terrain_map.proportions))).to(device)
        self.family_ids = torch.repeat_interleave(torch.arange(terrain_map.cols, device=device), counts)
        self.level_counts = torch.full((terrain_map.cols,), terrain_map.rows, device=device, dtype=torch.long)
        self.levels = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.success_streak = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.failure_streak = torch.zeros_like(self.success_streak)
        self.last_success = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.episode_start_pos_w = torch.zeros(num_envs, 2, device=device)
        self.commanded_displacement_w = torch.zeros_like(self.episode_start_pos_w)
        if not self.enabled and not terrain_map.plane:
            self.levels = torch.randint(terrain_map.rows, (num_envs,), device=device)

    @property
    def max_level(self):
        return self.map.rows - 1

    def sample(self, ids):
        """重置保留已由行走表现决定的等级，不按训练进度重新抽样。"""
        del ids

    def reset(self, ids, positions):
        """以实际出生位置开始新回合，手动重置不参与升降。"""
        self.episode_start_pos_w[ids] = positions
        self.commanded_displacement_w[ids] = 0

    def advance(self, command, yaw, dt):
        """按来源时序累计已执行命令的世界坐标位移向量。"""
        if not self.enabled:
            return
        vx, vy = command[:, :2].unbind(-1)
        velocity = torch.stack((yaw.cos() * vx - yaw.sin() * vy, yaw.sin() * vx + yaw.cos() * vy), -1)
        self.commanded_displacement_w.add_(velocity * dt)

    def update(self, env, ids, command, terminated):
        """结算已结束回合，连续成功晋级，连续失败降级。"""
        if not self.enabled or ids.numel() == 0:
            return
        terrain = env.scene.terrain
        position = env.scene["robot"].data.root_link_pos_w[ids, :2]
        distance = (position - self.episode_start_pos_w[ids]).norm(dim=-1)
        speed = torch.linalg.vector_norm(command[ids, :2], dim=-1)
        active = speed > 0.1
        has_episode = (env.episode_length_buf[ids] > 0) & (env.common_step_counter > 0)
        flat = torch.zeros_like(active)
        if "flat" in self.map.family_names:
            flat = self.family_ids[ids] == self.map.family_names.index("flat")
        active &= ~flat
        sparse_names = {"high_wall", "high_platform"}
        sparse = torch.zeros_like(active)
        for name in sparse_names:
            if name in self.map.family_names:
                sparse |= self.family_ids[ids] == self.map.family_names.index(name)
        target = (speed * env.max_episode_length_s * 0.35).clamp(2.4, 4.0)
        sparse_target = (speed * env.max_episode_length_s * 0.5).clamp(0.8, 2.0)
        target = torch.where(sparse, sparse_target, target)
        success = active & ~terminated[ids] & (distance >= target) & has_episode
        failure = active & ~success & has_episode
        self.last_success.zero_()
        self.last_success[ids] = success
        self.success_streak[ids] = torch.where(
            success, self.success_streak[ids] + 1, torch.zeros_like(success)
        )
        self.failure_streak[ids] = torch.where(
            failure, self.failure_streak[ids] + 1, torch.zeros_like(failure)
        )
        success_required = torch.where(
            sparse,
            torch.full_like(self.success_streak[ids], 3),
            torch.full_like(self.success_streak[ids], 2),
        )
        failure_required = torch.where(
            sparse,
            torch.full_like(self.failure_streak[ids], 4),
            torch.full_like(self.failure_streak[ids], 3),
        )
        move_up = self.success_streak[ids] >= success_required
        move_down = self.failure_streak[ids] >= failure_required
        old_level = self.levels[ids]
        new_level = old_level + move_up.long() - move_down.long()
        new_level = new_level.clamp_(0, self.max_level)
        self.levels[ids] = new_level
        self.success_streak[ids] = torch.where(
            move_up, torch.zeros_like(self.success_streak[ids]), self.success_streak[ids]
        )
        self.failure_streak[ids] = torch.where(
            move_down, torch.zeros_like(self.failure_streak[ids]), self.failure_streak[ids]
        )
        terrain.terrain_levels[ids] = new_level + self.map.row_offset
        terrain.terrain_types[ids] = self.family_ids[ids] + self.map.rings
        terrain.env_origins[ids] = terrain.terrain_origins[
            terrain.terrain_levels[ids], terrain.terrain_types[ids]
        ]

    def origins(self, ids):
        return self.map.spawn_origins(self.family_ids[ids], self.levels[ids])

    def state_dict(self):
        return {
            "family_ids": self.family_ids.clone(),
            "levels": self.levels.clone(),
            "success_streak": self.success_streak.clone(),
            "failure_streak": self.failure_streak.clone(),
            "control_steps": self.control_steps,
        }

    def load_state_dict(self, state):
        self.family_ids.copy_(state["family_ids"].to(self.device))
        self.levels.copy_(state["levels"].to(self.device))
        if "success_streak" in state:
            self.success_streak.copy_(state["success_streak"].to(self.device))
            self.failure_streak.copy_(state["failure_streak"].to(self.device))
        else:
            self.success_streak.zero_()
            self.failure_streak.zero_()
        self.control_steps = state["control_steps"]

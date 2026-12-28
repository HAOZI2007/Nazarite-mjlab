# Copyright (c) 2026-2027 zh
"""内容：保持固定HIM速度范围，按XZ2 HIM行走表现升降地形难度。"""

import math
from copy import deepcopy

import numpy as np
import torch

from mjlab.terrains.terrain_entity import _proportional_counts

from .traversal import ObstacleTraversal


class CommandCurriculum:
    """只提供固定范围与进度计数，不进行速度课程。"""

    def __init__(self, cfg, families, device="cpu"):
        self.cfg = deepcopy(cfg)
        self.device = torch.device(device)
        self.control_steps = 0
        self.bounds = torch.tensor(
            self.cfg.initial_ranges, dtype=torch.float32, device=self.device
        ).flatten()
        self.standing_probability = torch.tensor(
            self.cfg.rel_standing_envs, device=self.device
        )

    @property
    def iteration(self):
        return self.control_steps

    def parameters(self, family_ids):
        return (
            self.bounds.expand(family_ids.numel(), -1),
            self.standing_probability.expand(family_ids.numel(), 1),
        )

    def state_dict(self):
        return {"control_steps": self.control_steps}

    def load_state_dict(self, state):
        self.control_steps = state["control_steps"]


class TerrainCurriculum:
    """Score the completed family first, then switch tiles with independent progress."""

    def __init__(
        self, terrain_map, num_envs, max_init_level=0, *, enabled=True, device="cpu"
    ):
        self.map = terrain_map
        self.cfg = terrain_map.cfg
        self.enabled = enabled and not terrain_map.plane
        self.device = torch.device(device)
        self.control_steps = 0
        counts = torch.from_numpy(
            _proportional_counts(num_envs, np.asarray(terrain_map.proportions))
        ).to(device)
        self.family_ids = torch.repeat_interleave(
            torch.arange(terrain_map.cols, device=device), counts
        )
        self.base_probabilities = torch.tensor(
            terrain_map.proportions, device=device, dtype=torch.float32
        )
        self.success_ema = torch.full_like(self.base_probabilities, 0.5)
        self.episode_counts = torch.zeros(
            terrain_map.cols, device=device, dtype=torch.long
        )
        self.levels = torch.zeros_like(self.family_ids)
        # Keep the bank and regular streaks independent of temporary wall trials.
        self.wall_override = torch.full_like(self.levels, -1)
        self.success_streak = torch.zeros_like(self.family_ids)
        self.failure_streak = torch.zeros_like(self.family_ids)
        self.last_success = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.episode_start_pos_w = torch.zeros(num_envs, 2, device=device)
        self.moved = torch.zeros_like(self.last_success)
        self.bank = torch.zeros(
            num_envs, terrain_map.cols, 3, device=device, dtype=torch.long
        )
        self.sparse = torch.tensor(
            [
                name in ("high_wall", "high_platform", "slope_up", "slope_down")
                for name in terrain_map.family_names
            ],
            device=device,
        )
        self.min_flat_count = 0
        self.traversal = None
        if self.enabled:
            if (
                not 0 < self.cfg.type_success_ema_alpha <= 1
                or self.cfg.adaptive_sampling_floor <= 0
                or self.cfg.adaptive_sampling_temperature <= 0
                or self.cfg.adaptive_warmup_episodes < 0
                or not 0 <= self.cfg.high_wall_min_probability < 1
                or not 0 <= self.cfg.flat_min_fraction < 1 - self.cfg.high_wall_min_probability
                or not 0 <= self.cfg.high_wall_challenge_probability <= 1
                or self.cfg.high_wall_max_init_level < 0
                or self.cfg.high_wall_promotion_wins < 1
                or max_init_level < 0
            ):
                raise ValueError("Invalid terrain curriculum configuration")
            self.traversal = ObstacleTraversal(terrain_map, num_envs, device)
            self.wall = self.traversal.wall
            self.flat = self.map.family_names.index("flat")
            self.min_flat_count = math.ceil(num_envs * self.cfg.flat_min_fraction)
            if self.cfg.high_wall_finetune:
                weights = np.zeros(self.map.rows)
                for lo, hi, weight in self.cfg.high_wall_level_groups:
                    if not 0 <= lo <= hi <= self.max_level or weight < 0:
                        raise ValueError("Invalid high_wall_level_groups for this map")
                    weights[lo : hi + 1] += weight / (hi - lo + 1)
                if not np.isclose(weights.sum(), 1.0):
                    raise ValueError("Wall group probabilities must sum to one")
                self.wall_cdf = torch.as_tensor(
                    weights.cumsum(), device=device, dtype=torch.float32
                )
            self.bank[:, :, 0].random_(0, min(max_init_level, self.max_level) + 1)
            wall_max = min(self.cfg.high_wall_max_init_level, self.max_level)
            self.bank[:, self.wall, 0].random_(0, wall_max + 1)
            self.bank[:, self.flat, 0] = 0
            self._select(torch.arange(num_envs, device=device), self.family_ids.clone())
        elif not terrain_map.plane:
            self.levels.random_(0, terrain_map.rows)

    @property
    def max_level(self):
        return self.map.rows - 1

    def set_initial_families(self, families):
        if not self.enabled:
            self.family_ids.copy_(families)
            return
        ids = torch.arange(self.family_ids.numel(), device=self.device)
        self._select(ids, families.long())

    def _ensure_flat_count(self, ids, families):
        """仅调配即将出生的行。实际占比同时受各类回合长度和异步重置影响。"""
        if not self.min_flat_count:
            return families
        remaining = (self.family_ids == self.flat).sum() - (
            self.family_ids[ids] == self.flat
        ).sum()
        deficit = self.min_flat_count - remaining - (families == self.flat).sum()
        # 打乱候选顺序，避免初始地形按列排列时集中挤占某一类地形。
        order = torch.randperm(ids.numel(), device=self.device)
        proposed = families[order]
        ordinary = (proposed != self.flat) & (proposed != self.wall)
        wall = proposed == self.wall
        replace = (ordinary & (ordinary.cumsum(0) <= deficit)) | (
            wall & (wall.cumsum(0) <= deficit - ordinary.sum())
        )
        adjusted = families.clone()
        adjusted[order] = torch.where(replace, self.flat, proposed)
        return adjusted

    def _select(self, ids, families):
        families = self._ensure_flat_count(ids, families)
        self.family_ids[ids] = families
        self.wall_override[ids] = -1
        levels, wins, losses = self.bank[ids, families].unbind(-1)
        self.levels[ids] = levels
        self.success_streak[ids] = wins
        self.failure_streak[ids] = losses

    @property
    def episode_levels(self):
        if not self.enabled:
            return self.levels
        return torch.where(self.wall_override >= 0, self.wall_override, self.levels)

    def sample_wall_levels(self, ids):
        """Draw only at spawn. A challenge never replaces the regular curriculum row."""
        if not self.enabled:
            return
        # The first spawn uses the configured initial rows.
        if not self.cfg.high_wall_finetune and self.control_steps == 0:
            return
        wall = self.family_ids[ids] == self.wall
        draw = torch.rand(ids.shape, device=self.device)
        if self.cfg.high_wall_finetune:
            trial = torch.searchsorted(self.wall_cdf, draw, right=True).clamp_max(
                self.max_level
            )
        else:
            base = self.levels[ids]
            wall &= (draw < self.cfg.high_wall_challenge_probability) & (
                base < self.max_level
            )
            trial = (base + torch.randint_like(base, 1, 3)).clamp_max(self.max_level)
        self.wall_override[ids] = torch.where(wall, trial, -1)

    def reset(self, ids, positions):
        self.episode_start_pos_w[ids] = positions
        self.moved[ids] = False
        if self.traversal is not None:
            self.traversal.reset(ids)

    def advance(self, env, command, foot_ids):
        if self.traversal is None:
            return
        self.moved |= command[:, :2].norm(dim=1) > 0.1
        data = env.scene["robot"].data
        contact = env.scene["feet_ground_contact"].data
        return self.traversal.advance(
            self.family_ids,
            self.episode_levels,
            env.scene.env_origins,
            data.root_link_pos_w,
            data.site_pos_w[:, foot_ids],
            (contact.found > 0) & (contact.force[..., 2].abs() > 1.0),
            env.step_dt,
        )

    def _record_results(self, families, active, success):
        counts = torch.zeros_like(self.episode_counts).scatter_add_(
            0, families, active.long()
        )
        wins = torch.zeros_like(self.success_ema).scatter_add_(
            0, families, success.float()
        )
        rates = wins / counts.clamp_min(1)
        self.success_ema.lerp_(
            rates, (counts > 0).float() * self.cfg.type_success_ema_alpha
        )
        self.episode_counts += counts

    def sampling_probabilities(self):
        weakness = self.cfg.adaptive_sampling_floor + 1 - self.success_ema
        weights = self.base_probabilities * weakness.pow(
            self.cfg.adaptive_sampling_temperature
        )
        probabilities = weights / weights.sum()
        if not self.enabled:
            return probabilities
        # Clamp the normalized probability and preserve all other relative odds.
        current = probabilities[self.wall]
        target = current.clamp_min(self.cfg.high_wall_min_probability)
        result = probabilities * ((1 - target) / (1 - current).clamp_min(1e-8))
        result[self.wall] = target
        return result

    def resample(self, ids):
        """Called after metrics have consumed the completed family's result."""
        if not self.enabled or not self.cfg.adaptive_type_sampling or not ids.numel():
            return
        if (
            self.episode_counts.sum()
            < self.cfg.adaptive_warmup_episodes * self.map.cols
        ):
            return
        families = torch.multinomial(
            self.sampling_probabilities(), ids.numel(), replacement=True
        )
        self._select(ids, families)

    def update(self, env, ids, command, terminated):
        if self.traversal is None or not ids.numel():
            return
        families = self.family_ids[ids]
        position = env.scene["robot"].data.root_link_pos_w[ids, :2]
        distance = (position - self.episode_start_pos_w[ids]).norm(dim=-1)
        speed = command[ids, :2].norm(dim=-1)
        active = speed > 0.1
        # A mixed-direction stair episode may finish under a standing command.
        active |= (families == self.traversal.climb) & self.moved[ids]
        active &= (env.episode_length_buf[ids] > 0) & (env.common_step_counter > 0)
        sparse = self.sparse[families]
        travel = speed * env.max_episode_length_s
        target = torch.where(
            sparse, (travel * 0.5).clamp(0.8, 2.0), (travel * 0.35).clamp(2.4, 4.0)
        )
        relative_x = position[:, 0] - env.scene.env_origins[ids, 0]
        success = (
            active
            & ~terminated[ids]
            & self.traversal.successes(ids, families, relative_x, distance >= target)
        )
        self.last_success[ids] = success
        self._record_results(families, active, success)

        graded = active & (families != self.map.family_names.index("flat"))
        wins = torch.where(graded & success, self.success_streak[ids] + 1, 0)
        losses = torch.where(graded & ~success, self.failure_streak[ids] + 1, 0)
        required = torch.where(
            families == self.wall,
            self.cfg.high_wall_promotion_wins,
            torch.where(sparse, 3, 2),
        )
        up = wins >= required
        down = losses >= torch.where(sparse, 4, 3)
        old = self.levels[ids]
        new = (old + up.long() - down.long()).clamp_(0, self.max_level)
        # HIM revisits easy and upper-half rows after mastering a normal tile.
        revisit = up & (old == self.max_level) & ~sparse
        high = torch.randint(
            self.map.rows // 2, self.map.rows, old.shape, device=self.device
        )
        restart = torch.where(torch.rand(old.shape, device=self.device) < 0.2, 0, high)
        trial = self.wall_override[ids] >= 0
        self.levels[ids] = torch.where(trial, old, torch.where(revisit, restart, new))
        self.success_streak[ids] = torch.where(
            trial, self.success_streak[ids], torch.where(up, 0, wins)
        )
        self.failure_streak[ids] = torch.where(
            trial, self.failure_streak[ids], torch.where(down, 0, losses)
        )
        self._store(ids)

    def _store(self, ids):
        self.bank[ids, self.family_ids[ids]] = torch.stack(
            (self.levels[ids], self.success_streak[ids], self.failure_streak[ids]), -1
        )

    def origins(self, ids):
        return self.map.spawn_origins(self.family_ids[ids], self.episode_levels[ids])

    def state_dict(self):
        return {
            "family_ids": self.family_ids.clone(),
            "levels": self.levels.clone(),
            "episode_levels": self.episode_levels.clone(),
            "success_streak": self.success_streak.clone(),
            "failure_streak": self.failure_streak.clone(),
            "control_steps": self.control_steps,
            "family_names": self.map.family_names,
            "bank": self.bank.clone(),
            "success_ema": self.success_ema.clone(),
            "episode_counts": self.episode_counts.clone(),
        }

    def load_state_dict(self, state):
        self.control_steps = state["control_steps"]
        if (
            self.map.plane
            or tuple(state.get("family_names", self.map.family_names))
            != self.map.family_names
        ):
            return
        # Per-environment rows may be resized. Global per-family statistics must
        # never be sliced, even when the checkpoint happens to contain eight envs.
        families = state["family_ids"].to(self.device)
        ids = torch.arange(self.family_ids.numel(), device=self.device)
        rows = ids % families.numel()
        if "bank" in state:
            self.bank.copy_(state["bank"].to(self.device)[rows])
            self.bank[:, :, 0].clamp_(0, self.max_level)
            self.success_ema.copy_(state["success_ema"])
            self.episode_counts.copy_(state["episode_counts"])
            self._select(ids, families[rows])
        else:
            self.family_ids.copy_(families[rows])
            self.levels.copy_(
                state["levels"].to(self.device)[rows].clamp(0, self.max_level)
            )
            for key in ("success_streak", "failure_streak"):
                if key in state:
                    getattr(self, key).copy_(state[key].to(self.device)[rows])
            self._store(ids)
            if self.min_flat_count:
                self._select(ids, self.family_ids.clone())

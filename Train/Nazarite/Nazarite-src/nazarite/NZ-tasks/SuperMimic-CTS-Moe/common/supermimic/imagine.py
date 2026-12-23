# Copyright (c) 2026-2027 zh
"""内容：编译可微想象单步与完整返回递推，保留末端价值导数及固定目标。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .compilation import compile_kernel
from .interfaces import TaskState, append_history


@dataclass
class ImaginedData:
    objective: Tensor
    rewards: Tensor
    failures: Tensor
    features: Tensor
    survival: Tensor
    discounted_reward: Tensor
    bootstrap: Tensor
    survivals: Tensor


class Imagination:
    def __init__(self, task, actor, model, critic, config, *, teacher: bool):
        self.task, self.actor, self.model, self.critic, self.config = task, actor, model, critic, config
        self.teacher = teacher
        self.step = (compile_kernel(self._step, config.compile_backend,
                                    fallback_random=False, emulate_precision_casts=False)
                     if config.compile_imagination else self._step)
        self.endpoint = (compile_kernel(self._endpoint, config.compile_backend,
                                        fallback_random=False, emulate_precision_casts=False)
                         if config.compile_imagination else self._endpoint)
        self._return_kernel = (compile_kernel(self._lambda_returns, config.compile_backend)
                               if config.compile_imagination else self._lambda_returns)

    def _step(self, state: TaskState, history: Tensor, ground_z: Tensor):
        scan = self.task.terrain_scan(state, ground_z)
        privileged = self.task.privileged_from_scan(state, scan)
        if self.teacher:
            action = self.actor.teacher_action(history, privileged)
        else:
            action = self.actor(history)
        with torch.no_grad():
            features = self._value_features(privileged)
        delta = self.model.predict_delta(self.task.model_input_from_scan(state, action, scan))
        physical, next_ground_z = self.task.integrate_imagination(state, action, delta, ground_z)
        predicted = self.task.advance(state, action, physical)
        failure = self.task.soft_termination(predicted)
        reward = self.task.reward(state, action, predicted, failure)
        frame = self.task.observe(predicted, noisy=True)
        return predicted, append_history(history, frame), reward, failure, features, next_ground_z

    def _endpoint(self, state: TaskState, ground_z: Tensor):
        """末端价值保留机身高度导数及地形 relief 的停止梯度。"""
        privileged = self.task.privileged_from_scan(state, self.task.terrain_scan(state, ground_z))
        features = self._value_features(privileged)
        return features, self.critic(features)

    def _value_features(self, privileged: Tensor) -> Tensor:
        role = torch.full_like(privileged[..., :1], float(self.teacher))
        return torch.cat((privileged, role), dim=-1)

    def rollout(self, seed) -> ImaginedData:
        cfg = self.config
        state, history = seed.state, seed.history
        ground_z = self.task.prepare_imagination(state)
        survival = torch.ones(history.shape[0], device=history.device)
        discounted = torch.zeros_like(survival)
        rewards, failures, features, survivals = [], [], [], []
        for step in range(cfg.horizon):
            survivals.append(survival)
            state, history, reward, failure, feature, ground_z = self.step(state, history, ground_z)
            discounted = discounted + cfg.gamma ** step * survival * reward
            survival = survival * (1 - failure)
            rewards.append(reward.detach())
            failures.append(failure.detach())
            features.append(feature.detach())
        endpoint, endpoint_value = self.endpoint(state, ground_z)
        bootstrap = cfg.gamma ** cfg.horizon * survival * endpoint_value
        features.append(endpoint.detach())
        survivals.append(survival)
        return ImaginedData(discounted + bootstrap, torch.stack(rewards, dim=1), torch.stack(failures, dim=1),
                            torch.stack(features, dim=1), survival, discounted, bootstrap,
                            torch.stack(survivals, dim=1).detach())

    @torch.no_grad()
    def lambda_returns(self, data: ImaginedData) -> Tensor:
        return self._return_kernel(data)

    @torch.no_grad()
    def _lambda_returns(self, data: ImaginedData) -> Tensor:
        """固定价值快照；按参考对累计存活做比值，保留其低存活数值语义。"""
        values = self.critic(data.features)
        targets = torch.empty_like(data.rewards)
        tail = values[:, -1]
        for step in reversed(range(self.config.horizon)):
            continuation = data.survivals[:, step + 1] / data.survivals[:, step].clamp_min(1e-6)
            tail = data.rewards[:, step] + self.config.gamma * continuation * (
                (1 - self.config.lam) * values[:, step + 1] + self.config.lam * tail)
            targets[:, step] = tail
        return targets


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
    initial_velocity: Tensor


class RelativeActionGradClip(torch.autograd.Function):
    """动作前向恒等；反向按行范数中位数裁剪，地板由完整想象批量决定。"""

    @staticmethod
    def forward(ctx, action, multiplier, floor):
        ctx.multiplier, ctx.floor = multiplier, floor
        return action

    @staticmethod
    def backward(ctx, gradient):
        norms = gradient.norm(dim=-1)
        threshold = ctx.multiplier * norms.median().clamp_min(ctx.floor)
        scale = (threshold / (norms + 1e-8)).clamp_max(1.0)
        return gradient * scale.unsqueeze(-1), None, None


class Imagination:
    def __init__(self, task, actor, model, critic, event_head, config):
        self.task, self.actor, self.model, self.critic, self.config = (
            task,
            actor,
            model,
            critic,
            config,
        )
        self.event_head = event_head
        self.step = (
            compile_kernel(
                self._step,
                config.compile_backend,
                fallback_random=False,
                emulate_precision_casts=False,
            )
            if config.compile_imagination
            else self._step
        )
        self.endpoint = (
            compile_kernel(
                self._endpoint,
                config.compile_backend,
                fallback_random=False,
                emulate_precision_casts=False,
            )
            if config.compile_imagination
            else self._endpoint
        )
        self._return_kernel = (
            compile_kernel(self._lambda_returns, config.compile_backend)
            if config.compile_imagination
            else self._lambda_returns
        )

    def _step(
        self,
        state: TaskState,
        history: Tensor,
        ground_z: Tensor,
        foot_yaw: Tensor,
        weights,
    ):
        heightmap = self.task.actor_heightmap_from_ground(state, ground_z)
        feet_height = self.task.feet_height_from_kinematics(
            state.physical, ground_z, foot_yaw
        )
        action, velocity = self.actor.action_and_velocity(
            history, heightmap, self.task.actor_mask(state)
        )
        action = RelativeActionGradClip.apply(
            action,
            self.config.action_grad_clip_multiplier,
            1e-4 * (2048.0 / self.config.imag_batch),
        )
        with torch.no_grad():
            features = self.task.privileged_from_features(
                state, heightmap, feet_height.detach()
            )
        inputs = self.task.model_input_from_features(
            state, action, heightmap, feet_height
        )
        normalized = self.model.input_norm(inputs)
        delta = self.model.predict_normalized(normalized, weights)
        physical, next_ground_z, next_foot_yaw, kinematics = (
            self.task.integrate_imagination(state, delta, ground_z)
        )
        predicted = self.task.advance(state, action, physical)
        event_probability = self.event_head(normalized).sigmoid()
        failure = self.task.imagined_failure_from_ground(
            predicted, event_probability, next_ground_z
        )
        reward = self.task.reward_from_kinematics(
            state, action, predicted, failure, kinematics
        )
        frame = self.task.observe(predicted, noisy=True)
        return (
            predicted,
            append_history(history, frame),
            reward,
            failure,
            features,
            next_ground_z,
            next_foot_yaw,
            velocity,
        )

    def _endpoint(self, state, ground_z, foot_yaw):
        heightmap = self.task.actor_heightmap_from_ground(state, ground_z)
        feet_height = self.task.feet_height_from_kinematics(
            state.physical, ground_z, foot_yaw
        )
        endpoint = self.task.privileged_from_features(state, heightmap, feet_height)
        return endpoint, self.critic(endpoint)

    def rollout(self, seed, weights) -> ImaginedData:
        cfg = self.config
        state, history = seed.state, seed.history
        ground_z, foot_yaw = self.task.prepare_imagination(state)
        survival = torch.ones(history.shape[0], device=history.device)
        discounted = torch.zeros_like(survival)
        rewards, failures, features, survivals = [], [], [], []
        for step in range(cfg.horizon):
            survivals.append(survival)
            state, history, reward, failure, feature, ground_z, foot_yaw, velocity = (
                self.step(state, history, ground_z, foot_yaw, weights)
            )
            if step == 0:
                initial_velocity = velocity
            discounted = discounted + cfg.gamma**step * survival * reward
            survival = survival * (1 - failure)
            rewards.append(reward.detach())
            failures.append(failure.detach())
            features.append(feature.detach())
        endpoint, value = self.endpoint(state, ground_z, foot_yaw)
        bootstrap = cfg.gamma**cfg.horizon * survival * value
        features.append(endpoint.detach())
        survivals.append(survival)
        return ImaginedData(
            discounted + bootstrap,
            torch.stack(rewards, dim=1),
            torch.stack(failures, dim=1),
            torch.stack(features, dim=1),
            survival,
            discounted,
            bootstrap,
            torch.stack(survivals, dim=1).detach(),
            initial_velocity,
        )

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
            continuation = data.survivals[:, step + 1] / data.survivals[
                :, step
            ].clamp_min(1e-6)
            tail = data.rewards[:, step] + self.config.gamma * continuation * (
                (1 - self.config.lam) * values[:, step + 1] + self.config.lam * tail
            )
            targets[:, step] = tail
        return targets

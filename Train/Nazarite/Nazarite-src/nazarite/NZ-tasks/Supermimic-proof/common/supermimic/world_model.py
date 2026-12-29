# Copyright (c) 2026-2027 zh
"""内容：提供统计归一化、预测位姿自回归动力学网络及独立终态事件头。"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .compilation import compile_kernel
from .interfaces import TaskState


class RunningNorm(nn.Module):
    """按参考实现合并总体方差；前向固定统计，不隐式更新。"""

    def __init__(self, width: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("var", torch.ones(width))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, values: Tensor, mask: Tensor | None = None):
        """合并本批总体统计，掩码全部关闭时保留已有统计。"""
        values = values.reshape(-1, self.mean.numel())
        if mask is None:
            variance, mean = torch.var_mean(values, dim=0, correction=0)
            count = self.count.new_full((), values.shape[0])
        else:
            count = mask.sum().to(self.count.dtype)
            safe = torch.where(mask[:, None], values, 0)
            mean = safe.sum(dim=0) / count.clamp_min(1)
            centered = torch.where(mask[:, None], values - mean, 0)
            variance = centered.square().sum(dim=0) / count.clamp_min(1)
        total = self.count + count
        difference = mean - self.mean
        updated_var = (
            self.var * self.count
            + variance * count
            + difference.square() * self.count * count / total
        ) / total
        updated_mean = self.mean + difference * count / total
        active = count > 0
        self.var.copy_(torch.where(active, updated_var, self.var))
        self.mean.copy_(torch.where(active, updated_mean, self.mean))
        self.count.copy_(torch.where(active, total, self.count))

    def forward(self, values: Tensor) -> Tensor:
        return ((values - self.mean) / (self.var.sqrt() + 1e-6)).clamp(-10.0, 10.0)

    def unnormalize(self, values: Tensor) -> Tensor:
        return values * (self.var.sqrt() + 1e-6) + self.mean


class WorldModel(nn.Module):
    """任务决定残差坐标；网络只学习记录物理转移，不学习奖励或失败头。"""

    def __init__(self, task, hidden):
        super().__init__()
        self.task = task
        self.spec = task.spec
        layers, width = [], task.model_input_dim
        for hidden_width in hidden:
            layers.extend(
                (nn.Linear(width, hidden_width), nn.LayerNorm(hidden_width), nn.SiLU())
            )
            width = hidden_width
        layers.append(nn.Linear(width, task.spec.delta_dim))
        self.net = nn.Sequential(*layers)
        self.input_norm = RunningNorm(task.model_input_dim)
        self.output_norm = RunningNorm(task.spec.delta_dim)
        self.use_bf16 = False
        self._compiled_supervised = None

    def configure_supervised_compile(self, *, enabled: bool, backend: str):
        """整体编译自回归监督与损失；执行设置不进入模型参数或检查点。"""
        self._compiled_supervised = (
            compile_kernel(self._loss, backend) if enabled else None
        )

    @torch.no_grad()
    def update_stats(
        self,
        state: TaskState,
        action: Tensor,
        target: TaskState,
        mask: Tensor | None = None,
    ):
        self.input_norm.update(self.task.model_input(state, action), mask)
        self.output_norm.update(self.task.model_target(state, target), mask)

    def forward(self, state: TaskState, action: Tensor) -> TaskState:
        return self.predict(state, action)[0]

    def predict(self, state: TaskState, action: Tensor) -> tuple[TaskState, Tensor]:
        """共享一次网络前向，监督同时取得推进状态与未施加输出链接的原始预测。"""
        inputs = self.task.model_input(state, action)
        return self.predict_from_input(state, action, inputs)

    def predict_from_input(
        self, state: TaskState, action: Tensor, inputs: Tensor
    ) -> tuple[TaskState, Tensor]:
        """消费已装配的输入，供同一状态的高程查询显式复用。"""
        delta = self.predict_delta(inputs)
        physical = self.task.integrate(state, action, delta)
        return self.task.advance(state, action, physical), delta

    def predict_delta(self, inputs: Tensor) -> Tensor:
        """网络残差与任务推进分开，监督可直接消费广义状态。"""
        return self.predict_normalized(self.input_norm(inputs))

    def frozen_weights(self) -> dict[str, Tensor]:
        """仅转换每组 Linear／LayerNorm／SiLU 的首层和末端 Linear，保留归一化参数精度。"""
        return {
            f"{index}.{name}": parameter.bfloat16()
            for index in range(0, len(self.net), 3)
            for name, parameter in self.net[index].named_parameters()
        }

    def predict_normalized(
        self, normalized: Tensor, weights: dict[str, Tensor] | None = None
    ) -> Tensor:
        if weights is not None:
            with torch.autocast(
                normalized.device.type, dtype=torch.bfloat16, cache_enabled=False
            ):
                network_delta = torch.func.functional_call(
                    self.net, weights, normalized, tie_weights=False
                )
            network_delta = network_delta.float()
        elif self.use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                network_delta = self.net(normalized)
            network_delta = network_delta.float()
        else:
            network_delta = self.net(normalized)
        return self.output_norm.unnormalize(network_delta)

    def loss(self, window) -> Tensor:
        return (
            self._loss(window)
            if self._compiled_supervised is None
            else self._compiled_supervised(window)
        )

    def loss_scale(self) -> Tensor:
        """默认沿用输出统计；残差模型可独立定义物理状态误差尺度。"""
        return self.output_norm.var.sqrt() + 1e-6

    def supervised_loss(self, current, predicted, target, delta, scale) -> Tensor:
        """默认监督标准化物理误差；任务子类可定义其分类输出的损失。"""
        del delta
        error = self.task.model_error(current, predicted, target) / scale
        return error.square().mean(-1)

    def _loss(self, window) -> Tensor:
        current = window.initial
        scale = self.loss_scale()
        total = current.physical.new_zeros(())
        for step in range(window.actions.shape[1]):
            target = window.targets.index((slice(None), step))
            action = window.actions[:, step]
            predicted, delta = self.predict(current, action)
            loss = self.supervised_loss(current, predicted, target, delta, scale)
            total = total + (loss * window.valid[:, step]).sum()
            # 本协议的记忆只含记录动作与外生计时，按日志恢复命令重采样；物理状态始终回喂预测。
            current = TaskState(
                predicted.physical, target.memory, target.command, target.context
            )
        return total / window.valid.sum().clamp_min(1)


class TerminalEventHead(nn.Module):
    """独立FP32事件网络；输入已归一化，不参与世界模型的参数或优化器分组。"""

    def __init__(self, input_dim, hidden):
        super().__init__()
        layers, width = [], input_dim
        for hidden_width in hidden:
            layers.extend((nn.Linear(width, hidden_width), nn.SiLU()))
            width = hidden_width
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        # 仅沿用隔离T1a的初始化先验，不代表已完成接触概率校准。
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(0.0025 / (1 - 0.0025)))

    def forward(self, normalized_inputs):
        return self.net(normalized_inputs).squeeze(-1)

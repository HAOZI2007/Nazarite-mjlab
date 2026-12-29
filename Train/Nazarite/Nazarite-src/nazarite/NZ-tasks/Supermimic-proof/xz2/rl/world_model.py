# Copyright (c) 2026-2027 zh
"""内容：实现XZ2残差／增量统计及共享地面高度的自回归监督。"""

import torch
from torch.nn import functional as F

from ...common.supermimic.interfaces import TaskState
from ...common.supermimic.world_model import RunningNorm, WorldModel
from ..mdp.reference_state import (
    CONTACT_EVENTS,
    GENERALIZED_DELTA_DIM,
    MODEL_CONTACT,
    MODEL_EVENTS,
    MODEL_HISTORY_CONTACT,
    POSE,
)


class XZ2WorldModel(WorldModel):
    """BlinkMimic的残差／增量双统计；接触logit使用单位尺度。"""

    def __init__(self, task, hidden):
        super().__init__(task, hidden)
        # 与来源残差模型一致，初始输出为归一化目标均值。
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)
        self.increment_norm = RunningNorm(task.spec.delta_dim)
        # 来源BlinkMimic d264658 train.py ERR_FLOOR；顺序为p、旋转、v、w、q、qd。
        self.register_buffer(
            "core_error_floor",
            torch.tensor(
                [3e-3] * 3
                + [5e-3] * 3
                + [2e-2] * 3
                + [5e-2] * 3
                + [3e-3] * 12
                + [5e-2] * 12
            ),
        )

    @torch.no_grad()
    def update_stats(self, state, action, target, mask=None):
        super().update_stats(state, action, target, mask)
        self.increment_norm.update(self.task.model_increment(state, target), mask)
        count = (
            self.output_norm.count.new_full((), state.physical.shape[0])
            if mask is None
            else mask.sum()
        )
        active = count > 0
        for norm in (self.output_norm, self.increment_norm):
            for region in (MODEL_CONTACT, MODEL_HISTORY_CONTACT, MODEL_EVENTS):
                mean, variance = norm.mean[region], norm.var[region]
                mean.copy_(torch.where(active, 0, mean))
                variance.copy_(torch.where(active, 1, variance))

    def loss_scale(self):
        # 核心物理误差使用参考下限；任务辅助量继续采用原有标准差尺度。
        scale = self.increment_norm.var.sqrt() + 1e-6
        core = torch.maximum(
            (self.increment_norm.var[:GENERALIZED_DELTA_DIM] + 1e-8).sqrt(),
            self.core_error_floor,
        )
        return torch.cat((core, scale[GENERALIZED_DELTA_DIM:]), -1)

    def supervised_loss(self, current, predicted, target, delta, scale):
        """物理量保留原97维MSE，新增五项真实事件以未加类别权重的BCE监督。"""
        error = self.task.model_error(current, predicted, target)[
            :, : MODEL_EVENTS.start
        ]
        regression = (error / scale[: MODEL_EVENTS.start]).square().mean(-1)
        events = F.binary_cross_entropy_with_logits(
            delta[:, MODEL_EVENTS], target.physical[:, CONTACT_EVENTS], reduction="none"
        ).mean(-1)
        return regression + events

    def predict_step(self, current, action, ground_z):
        """监督只预测广义状态，不生成随后即被日志覆盖的命令与计时。"""
        delta = self.predict_delta(
            self.task.model_input_from_ground(current, action, ground_z)
        )
        generalized = self.task.dynamics.integrate(
            self.task.generalized_state_from_ground(current, ground_z),
            delta[:, :GENERALIZED_DELTA_DIM],
        )
        auxiliary = self.task.model_auxiliary(delta)
        return generalized, auxiliary, delta

    def _loss(self, window):
        current = window.initial
        ground_z = self.task.surface_height(current.physical[:, POSE][:, :2])
        scale = self.loss_scale()
        total = current.physical.new_zeros(())
        for step in range(window.actions.shape[1]):
            target = window.targets.index((slice(None), step))
            generalized, auxiliary, delta = self.predict_step(
                current, window.actions[:, step], ground_z
            )
            error = torch.cat(
                (
                    self.task.dynamics.error(
                        generalized, self.task.generalized_state(target)
                    ),
                    auxiliary - self.task.independent_auxiliary(target),
                ),
                -1,
            )[:, : MODEL_EVENTS.start]
            regression = (error / scale[: MODEL_EVENTS.start]).square().mean(-1)
            events = F.binary_cross_entropy_with_logits(
                delta[:, MODEL_EVENTS],
                target.physical[:, CONTACT_EVENTS],
                reduction="none",
            ).mean(-1)
            total = total + ((regression + events) * window.valid[:, step]).sum()
            if step + 1 < window.actions.shape[1]:
                ground_z = self.task.surface_height(generalized[0][:, :2])
                physical = self.task.physical_state_from_ground(
                    generalized, auxiliary, ground_z
                )
                current = TaskState(
                    physical, target.memory, target.command, target.context
                )
        return total / window.valid.sum().clamp_min(1)

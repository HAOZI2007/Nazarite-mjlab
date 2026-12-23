from __future__ import annotations

import torch
from torch import Tensor, nn

from .moe import MLP, L2Norm, Moe, RunningNorm


class StudentMoEEncoder(nn.Module):
    """用稠密混合专家编码观测历史，并输出潜特征、机身线速度和门控权重。"""

    def __init__(
        self,
        expert_num: int,
        input_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        latent_dim: int,
        velocity_dim: int = 3,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.velocity_dim = velocity_dim
        self.norm_layer = L2Norm()
        self.moe = Moe(
            expert_num=expert_num,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=self.latent_dim + self.velocity_dim,
            activation=activation,
        )

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded, weights = self.moe(obs)
        latent = self.norm_layer(encoded[..., : self.latent_dim])
        velocity = encoded[..., self.latent_dim : self.latent_dim + self.velocity_dim]
        return latent, velocity, weights


class HistoryActor(nn.Module):
    """复用本体历史布局、双路归一化及策略参数接口，编码器由具体策略装配。"""

    def __init__(self, spec, latent_dim):
        super().__init__()
        self.observation_dim = spec.observation_dim
        self.history_length = spec.history_length
        self.action_dim = spec.action_dim
        self.latent_dim = latent_dim
        self.velocity_dim = 3
        self.history_order = "frame_major_oldest_first"
        self.input_order = "latent_body_velocity_current_frame"
        self.normalizer = RunningNorm(self.observation_dim * self.history_length)
        self.frame_normalizer = RunningNorm(self.observation_dim)

    def policy_parameters(self):
        """想象目标与真实速度监督共同更新完整历史策略。"""
        return self.parameters()

    def framed(self, history: Tensor) -> Tensor:
        """接受[B,T,D]或展平的[B,T*D]；导出图传入展平历史，训练传入分帧历史。"""
        return (
            history
            if history.dim() == 3
            else history.reshape(-1, self.history_length, self.observation_dim)
        )

    def flatten_history(self, history: Tensor) -> Tensor:
        """外部历史按帧排列（旧到新）；展平后即估计器的逐帧输入布局。"""
        return self.framed(history).reshape(
            -1, self.observation_dim * self.history_length
        )

    @torch.no_grad()
    def prepare_statistics(self, history: Tensor):
        """两套独立统计均以环境为样本轴，保留历史帧各位置的特征。"""
        history = self.framed(history)
        return (
            self.normalizer.prepare_update(self.flatten_history(history)),
            self.frame_normalizer.prepare_update(history[:, -1]),
        )

    @torch.no_grad()
    def apply_statistics(self, statistics):
        """只提交本控制步已经统一校验的历史与当前帧统计。"""
        self.normalizer.apply_update(statistics[0])
        self.frame_normalizer.apply_update(statistics[1])

    @torch.no_grad()
    def update_statistics(self, history: Tensor):
        """独立入口即时校验；采集热路径通过准备／提交合并检查。"""
        statistics = self.prepare_statistics(history)
        if not torch.stack([item.finite for item in statistics]).all():
            raise FloatingPointError("Normalization data contains non-finite values")
        self.apply_statistics(statistics)


class MoeActor(HistoryActor):
    """盲本体 MoE 同时估计潜特征与当前机身线速度，保留原有策略梯度。"""

    def __init__(self, spec, config):
        super().__init__(spec, config.moe_latent_dim)
        self.encoder = StudentMoEEncoder(
            config.moe_expert_num,
            self.observation_dim * self.history_length,
            tuple(config.moe_hidden),
            self.latent_dim,
        )
        self.actor = MLP(
            self.latent_dim + self.velocity_dim + self.observation_dim,
            self.action_dim,
            tuple(config.actor_hidden),
        )

    @torch.jit.export
    def encode(self, history: Tensor) -> tuple[Tensor, Tensor]:
        """从包含当前帧的历史估计潜特征与同一时刻的机身xyz线速度。"""
        flattened = history.reshape(-1, self.observation_dim * self.history_length)
        latent, velocity, _ = self.encoder(self.normalizer(flattened))
        return latent, velocity

    def forward(self, history: Tensor) -> Tensor:
        """部署仍只接收本体历史，真实速度不进入策略输入。"""
        flattened = history.reshape(-1, self.observation_dim * self.history_length)
        latent, velocity = self.encode(flattened)
        return self.decode(flattened, latent, velocity)

    def decode(self, flattened: Tensor, latent: Tensor, velocity: Tensor) -> Tensor:
        current = self.frame_normalizer(flattened[:, -self.observation_dim :])
        return self.actor(torch.cat((latent, velocity, current), -1))


# ---------- 装配与价值网络 ----------


class CtsActor(MoeActor):
    """Teacher and student share the joint-action decoder."""

    def __init__(self, spec, config):
        super().__init__(spec, config)
        self.teacher_normalizer = RunningNorm(spec.privileged_dim)
        self.teacher_encoder = MLP(
            spec.privileged_dim, self.latent_dim, config.teacher_hidden
        )
        self.teacher_latent_norm = L2Norm()

    def policy_parameters(self):
        yield from self.actor.parameters()
        yield from self.teacher_encoder.parameters()

    def teacher_latent(self, privileged: Tensor) -> Tensor:
        return self.teacher_latent_norm(
            self.teacher_encoder(self.teacher_normalizer(privileged))
        )

    def teacher_action(self, history: Tensor, privileged: Tensor) -> Tensor:
        flat = self.flatten_history(history)
        _, velocity = self.encode(flat)
        return self.decode(flat, self.teacher_latent(privileged), velocity)

    def student_encoding(self, history: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.encoder(self.normalizer(self.flatten_history(history)))


def make_actor(spec, config):
    return CtsActor(spec, config)


class Critic(nn.Module):
    def __init__(self, width: int, hidden):
        super().__init__()
        self.normalizer = RunningNorm(width)
        self.net = MLP(width, 1, tuple(hidden))

    def forward(self, features: Tensor) -> Tensor:
        return self.net(self.normalizer(features)).squeeze(-1)

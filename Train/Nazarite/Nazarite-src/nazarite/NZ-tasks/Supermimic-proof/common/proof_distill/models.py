# Copyright (c) 2026-2027 zh
"""内容：实现 PROOF C2 镜像 2B 深度视觉学生网络（S1）与修正版确定性 RSSM 记忆（M1）。

参考来源：
    - proof-loco@2cc6875: proof_rl/models/proof_gate_student_{gru,rssm}_model.py,
      proof_rl/modules/rssm_memory.py
    - z_rl@c91193a: z_rl/modules/{cnn,rssm}.py
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..supermimic.policy import Mlp, ObservationNorm, ProofTeacherActor
from .config import STUDENT_MODEL_ID, ProofStudentModelCfg

# ---------- 深度编码器与修正版 RSSM 记忆 ----------


class DepthCNN(nn.Module):
    """两层卷积（LayerNorm + ReLU）接 MLP 投影，输入 (B, C, H, W) 输出 (B, proj_out)。"""

    def __init__(
        self,
        in_channels: int,
        image_hw: tuple[int, int],
        output_channels: tuple[int, ...],
        kernel_sizes: tuple[int, ...],
        strides: tuple[int, ...],
        proj_hidden: tuple[int, ...],
        proj_out: int,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        height, width = image_hw
        for out_ch, k, s in zip(output_channels, kernel_sizes, strides, strict=True):
            pad_h = math.ceil(
                (s * math.floor(height / s) - height - s + (k - 1) + 1) / 2
            )
            pad_w = math.ceil((s * math.floor(width / s) - width - s + (k - 1) + 1) / 2)
            conv = nn.Conv2d(
                channels, out_ch, kernel_size=k, stride=s, padding=(pad_h, pad_w)
            )
            nn.init.kaiming_normal_(conv.weight)
            nn.init.zeros_(conv.bias)
            height = math.floor((height + 2 * pad_h - k) / s + 1)
            width = math.floor((width + 2 * pad_w - k) / s + 1)
            layers.extend((conv, nn.LayerNorm([out_ch, height, width]), nn.ReLU()))
            channels = out_ch
        layers.append(nn.Flatten(start_dim=1))
        self.cnn = nn.Sequential(*layers)
        self.flat_dim = channels * height * width

        proj_layers: list[nn.Module] = []
        in_dim = self.flat_dim
        for hidden_dim in proj_hidden:
            proj_layers.extend((nn.Linear(in_dim, hidden_dim), nn.ReLU()))
            in_dim = hidden_dim
        proj_layers.append(nn.Linear(in_dim, proj_out))
        self.projector = nn.Sequential(*proj_layers)
        self.output_dim = proj_out

    def forward(self, depth_image: Tensor) -> Tensor:
        return self.projector(self.cnn(depth_image))


class DeterministicRSSMMemory(nn.Module):
    """后验均值确定性 RSSM 记忆，修复上游 tanh(SiLU) 负半轴截断缺陷，恢复完整 (-1, 1) 值域。"""

    def __init__(
        self, input_dim: int, output_dim: int, deter_dim: int = 128, stoch_dim: int = 32
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.transition = nn.GRUCell(stoch_dim, deter_dim)
        self.posterior_mean = nn.Sequential(
            nn.Linear(deter_dim + input_dim, stoch_dim),
            nn.LayerNorm(stoch_dim),
            nn.SiLU(),
        )
        # 末层线性读出后再施加 tanh，避免 SiLU 最小值 -0.2785 锁死负半轴表达。
        self.output_projection = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )
        self.hidden_state: tuple[Tensor, Tensor] | None = None

    def step(
        self, embed: Tensor, deter: Tensor, stoch: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        next_deter = self.transition(stoch, deter)
        next_stoch = self.posterior_mean(torch.cat((next_deter, embed), dim=-1))
        mu = torch.tanh(
            self.output_projection(torch.cat((next_deter, next_stoch), dim=-1))
        )
        return mu, next_deter, next_stoch

    def forward(self, embed: Tensor) -> Tensor:
        if self.hidden_state is None:
            deter = embed.new_zeros(embed.shape[0], self.deter_dim, dtype=torch.float32)
            stoch = embed.new_zeros(embed.shape[0], self.stoch_dim, dtype=torch.float32)
        else:
            deter, stoch = self.hidden_state
        mu, next_deter, next_stoch = self.step(embed, deter, stoch)
        self.hidden_state = (next_deter, next_stoch)
        return mu

    def reset(
        self,
        dones: Tensor | None = None,
        hidden_state: tuple[Tensor, Tensor] | None = None,
    ) -> None:
        if dones is None:
            self.hidden_state = hidden_state
        elif self.hidden_state is not None:
            mask = dones.reshape(-1, 1).bool()
            self.hidden_state = (
                torch.where(mask, 0.0, self.hidden_state[0]),
                torch.where(mask, 0.0, self.hidden_state[1]),
            )

    def detach_hidden_state(self, dones: Tensor | None = None) -> None:
        if self.hidden_state is None:
            return
        if dones is None:
            self.hidden_state = (
                self.hidden_state[0].detach(),
                self.hidden_state[1].detach(),
            )
        else:
            mask = dones.reshape(-1, 1).bool()
            self.hidden_state = (
                torch.where(mask, self.hidden_state[0].detach(), self.hidden_state[0]),
                torch.where(mask, self.hidden_state[1].detach(), self.hidden_state[1]),
            )


def hysteresis_gate(
    raw_gate: Tensor,
    previous_open: Tensor,
    close_threshold: float,
    open_threshold: float,
) -> Tensor:
    """双阈值迟滞二值门：关闭时 >= open_threshold 开启，开启时 < close_threshold 关闭。"""
    return torch.where(
        previous_open, raw_gate >= close_threshold, raw_gate >= open_threshold
    )


# ---------- C2 镜像 2B 深度视觉学生 ----------


class ProofEquivariantRssmStudent(nn.Module):
    """与 ProofTeacherActor 同构的 C2 成对 2B 深度视觉学生，无损继承教师本体编码与动作头。"""

    def __init__(
        self,
        teacher_spec,
        teacher_algo_cfg,
        observation_term_dims,
        symmetry,
        cfg: ProofStudentModelCfg,
    ):
        super().__init__()
        self.model_id = STUDENT_MODEL_ID
        self.cfg = cfg
        self.observation_dim = teacher_spec.observation_dim
        self.observation_term_dims = tuple(observation_term_dims)
        self.history_length = teacher_spec.history_length
        self.action_dim = teacher_spec.action_dim
        self.prop_latent_dim = teacher_algo_cfg.prop_latent_dim
        self.height_latent_dim = teacher_algo_cfg.height_latent_dim
        self.prop_encoder_hidden = tuple(teacher_algo_cfg.prop_encoder_hidden)
        self.actor_hidden = tuple(teacher_algo_cfg.actor_hidden)
        self.actor_input_dim = (
            self.prop_latent_dim + self.observation_dim + self.height_latent_dim
        )
        self.velocity_dim = len(symmetry.velocity_signs)
        self.log_var_min, self.log_var_max = cfg.log_var_clip
        self.close_threshold, self.open_threshold = cfg.gate_thresholds

        current_indices, offset = [], 0
        for width in self.observation_term_dims:
            current_indices.extend(
                range(
                    offset + (self.history_length - 1) * width,
                    offset + self.history_length * width,
                )
            )
            offset += self.history_length * width
        self.register_buffer(
            "current_frame_indices", torch.tensor(current_indices, dtype=torch.long)
        )
        self.register_buffer(
            "observation_permutation",
            torch.tensor(symmetry.observation_permutation, dtype=torch.long),
        )
        self.register_buffer(
            "observation_signs",
            torch.tensor(symmetry.observation_signs, dtype=torch.float32),
        )
        self.register_buffer(
            "action_permutation",
            torch.tensor(symmetry.action_permutation, dtype=torch.long),
        )
        self.register_buffer(
            "action_signs", torch.tensor(symmetry.action_signs, dtype=torch.float32)
        )
        self.register_buffer(
            "velocity_signs", torch.tensor(symmetry.velocity_signs, dtype=torch.float32)
        )

        # 复用与教师完全同构的归一化、本体编码器与动作头。
        self.normalizer = ObservationNorm(self.observation_dim * self.history_length)
        self.prop_encoder = Mlp(
            [
                self.observation_dim * self.history_length,
                *self.prop_encoder_hidden,
                self.prop_latent_dim,
            ],
            layer_norm=True,
        )
        self.actor = Mlp([self.actor_input_dim, *self.actor_hidden, self.action_dim])
        self.actor.initialize_head()

        # 视觉编码、修正版 RSSM 记忆、不确定性方差头与 OOD 门控头。
        self.depth_encoder = DepthCNN(
            in_channels=cfg.image_channels,
            image_hw=(cfg.image_height, cfg.image_width),
            output_channels=cfg.cnn_channels,
            kernel_sizes=cfg.cnn_kernel_sizes,
            strides=cfg.cnn_strides,
            proj_hidden=cfg.cnn_proj_hidden,
            proj_out=cfg.cnn_proj_out,
        )
        self.cnn_latent_dim = self.depth_encoder.output_dim
        self.memory = DeterministicRSSMMemory(
            input_dim=self.prop_latent_dim + self.cnn_latent_dim,
            output_dim=self.height_latent_dim,
            deter_dim=cfg.rssm_deter_dim,
            stoch_dim=cfg.rssm_stoch_dim,
        )
        self.log_var_head = Mlp(
            [
                self.height_latent_dim + self.cnn_latent_dim + self.prop_latent_dim,
                *cfg.log_var_hidden,
                self.height_latent_dim,
            ]
        )
        self.gate_head = Mlp(
            [
                self.prop_latent_dim + self.height_latent_dim + self.height_latent_dim,
                *cfg.gate_hidden,
                1,
            ]
        )
        self._gate_open: Tensor | None = None

    def load_from_teacher(self, teacher: ProofTeacherActor) -> None:
        """从高程教师严格继承归一化统计、本体编码器与动作头，实现盲走零误差冷启动。"""
        self.normalizer.load_state_dict(teacher.normalizer.state_dict(), strict=True)
        self.prop_encoder.load_state_dict(
            teacher.prop_encoder.state_dict(), strict=True
        )
        self.actor.load_state_dict(teacher.actor.state_dict(), strict=True)
        self.normalizer.requires_grad_(False)

    def flatten_history(self, history: Tensor) -> Tensor:
        framed = history.reshape(-1, self.history_length, self.observation_dim)
        return torch.cat(
            [
                term.flatten(1)
                for term in framed.split(self.observation_term_dims, dim=-1)
            ],
            dim=-1,
        )

    def mirror_observation(self, values: Tensor) -> Tensor:
        return (
            values.index_select(-1, self.observation_permutation)
            * self.observation_signs
        )

    def mirror_action(self, values: Tensor) -> Tensor:
        return values.index_select(-1, self.action_permutation) * self.action_signs

    def get_recurrent_state(self) -> tuple[tuple[Tensor, Tensor] | None, Tensor | None]:
        """获取循环隐状态与迟滞门状态的独立快照，供跨 rollout 与多 epoch BPTT 复用。"""
        hidden = (
            None
            if self.memory.hidden_state is None
            else (
                self.memory.hidden_state[0].detach().clone(),
                self.memory.hidden_state[1].detach().clone(),
            )
        )
        gate_open = (
            None if self._gate_open is None else self._gate_open.detach().clone()
        )
        return hidden, gate_open

    def reset(
        self,
        dones: Tensor | None = None,
        recurrent_state: tuple[tuple[Tensor, Tensor] | None, Tensor | None]
        | None = None,
    ) -> None:
        """按结束掩码清零两支状态，或整体恢复快照。"""
        if dones is None:
            if recurrent_state is None:
                self.memory.reset(None, None)
                self._gate_open = None
            else:
                hidden, gate_open = recurrent_state
                self.memory.reset(
                    None,
                    None if hidden is None else (hidden[0].clone(), hidden[1].clone()),
                )
                self._gate_open = None if gate_open is None else gate_open.clone()
            return
        dones_2b = torch.cat((dones.reshape(-1), dones.reshape(-1)), dim=0).bool()
        self.memory.reset(dones_2b)
        if self._gate_open is not None:
            self._gate_open = torch.where(dones_2b[:, None], False, self._gate_open)

    def detach_recurrent_state(self, dones: Tensor | None = None) -> None:
        if dones is None:
            self.memory.detach_hidden_state(None)
        else:
            dones_2b = torch.cat((dones.reshape(-1), dones.reshape(-1)), dim=0).bool()
            self.memory.detach_hidden_state(dones_2b)
        if self._gate_open is not None:
            self._gate_open = self._gate_open.detach()

    def compute_gate_from_features(
        self, prop_latent: Tensor, log_var: Tensor, mu: Tensor, previous_open: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """无状态计算门控输出，迟滞状态由调用方显式传入。"""
        gate_input = torch.cat(
            (prop_latent.detach(), log_var.detach(), mu.detach()), dim=-1
        )
        gate_logits = self.gate_head(gate_input).float()
        raw_gate = torch.sigmoid(gate_logits)
        gate_open = hysteresis_gate(
            raw_gate, previous_open, self.close_threshold, self.open_threshold
        )
        return gate_logits, raw_gate, gate_open

    def _compute_gate(
        self, prop_latent: Tensor, log_var: Tensor, mu: Tensor, force_open: bool
    ) -> tuple[Tensor, Tensor, Tensor]:
        if force_open:
            ones = log_var.new_ones(log_var.shape[0], 1, dtype=torch.float32)
            self._gate_open = torch.ones_like(ones, dtype=torch.bool)
            return ones.new_full(ones.shape, 20.0), ones, ones
        previous_open = (
            torch.zeros((log_var.shape[0], 1), dtype=torch.bool, device=log_var.device)
            if self._gate_open is None
            else self._gate_open
        )
        gate_logits, raw_gate, gate_open = self.compute_gate_from_features(
            prop_latent, log_var, mu, previous_open
        )
        self._gate_open = gate_open.detach()
        return gate_logits, raw_gate, gate_open.to(dtype=raw_gate.dtype)

    def encode_proprioception(
        self, obs_history: Tensor, *, use_bf16: bool = False
    ) -> tuple[Tensor, Tensor]:
        """编码成对本体观测，返回 FP32 潜变量与当前帧。"""
        framed = obs_history.reshape(-1, self.history_length, self.observation_dim)
        paired_obs = torch.cat((framed, self.mirror_observation(framed)), dim=0)
        normalized = self.normalizer(self.flatten_history(paired_obs).float())
        current = normalized.index_select(-1, self.current_frame_indices)
        with torch.amp.autocast(
            device_type=obs_history.device.type, enabled=use_bf16, dtype=torch.bfloat16
        ):
            prop_latent = self.prop_encoder(normalized)
        return prop_latent.float(), current

    def forward_from_features(
        self,
        prop_latent: Tensor,
        current: Tensor,
        cnn_latent: Tensor,
        *,
        force_open_gate: bool = False,
        use_bf16: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """复用已编码的成对特征，按控制节拍推进 RSSM、迟滞门与动作头。"""
        mu = self.memory(torch.cat((prop_latent, cnn_latent), dim=-1))
        var_input = torch.cat(
            (mu.detach(), cnn_latent.detach(), prop_latent.detach()), dim=-1
        )
        log_var = (
            self.log_var_head(var_input)
            .float()
            .clamp(self.log_var_min, self.log_var_max)
        )
        gate_logits, raw_gate, gate = self._compute_gate(
            prop_latent, log_var, mu, force_open_gate
        )
        actor_in = torch.cat((prop_latent, current, gate * mu), dim=-1)
        with torch.amp.autocast(
            device_type=current.device.type, enabled=use_bf16, dtype=torch.bfloat16
        ):
            actions_2b = self.actor(actor_in)
        orig, mirr = actions_2b.float().chunk(2, dim=0)
        actions = 0.5 * (orig + self.mirror_action(mirr))
        return actions, {
            "mu": mu,
            "log_var": log_var,
            "gate_logits": gate_logits,
            "raw_gate": raw_gate,
            "gate": gate,
        }

    def forward_with_context(
        self,
        obs_history: Tensor,
        depth_image: Tensor,
        *,
        force_open_gate: bool = False,
        use_bf16: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """执行 S1 成对 2B 前向，返回群投影动作 [B, 12] 及两支中间上下文 [2B, ...]。"""
        prop_latent, current = self.encode_proprioception(
            obs_history, use_bf16=use_bf16
        )
        paired_depth = torch.cat(
            (depth_image, torch.flip(depth_image, dims=(-1,))), dim=0
        )
        with torch.amp.autocast(
            device_type=obs_history.device.type, enabled=use_bf16, dtype=torch.bfloat16
        ):
            cnn_latent = self.depth_encoder(paired_depth).float()
        return self.forward_from_features(
            prop_latent,
            current,
            cnn_latent,
            force_open_gate=force_open_gate,
            use_bf16=use_bf16,
        )

    def forward(
        self, obs_history: Tensor, depth_image: Tensor, *, force_open_gate: bool = False
    ) -> Tensor:
        return self.forward_with_context(
            obs_history, depth_image, force_open_gate=force_open_gate
        )[0]

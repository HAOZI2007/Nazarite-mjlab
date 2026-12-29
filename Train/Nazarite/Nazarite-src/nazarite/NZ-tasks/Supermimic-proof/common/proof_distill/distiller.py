# Copyright (c) 2026-2027 zh
"""内容：实现 PROOF 深度学生在线 DAgger 蒸馏器、截断 BPTT 缓冲与 Muon+AdamW 分组优化。

参考来源：
    - proof-loco@2cc6875: proof_rl/algorithms/{proof_gate_distillation,vanilla_student_distillation}.py
    - z_rl@c91193a: z_rl/algorithms/distillation.py, z_rl/utils/opt.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..supermimic.compilation import compile_kernel
from ..supermimic.policy import ProofTeacherActor
from .config import STUDENT_MODEL_ID, ProofDistillAlgoCfg
from .models import ProofEquivariantRssmStudent, hysteresis_gate

# ---------- 教师成对监督目标 ----------


@torch.no_grad()
def _teacher_targets_from_features(
    teacher: ProofTeacherActor,
    prop_latent: Tensor,
    current: Tensor,
    heightmap: Tensor,
    exteroceptive_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """单次高程编码同时提供成对动作和高程潜变量监督。"""
    paired_heightmap = torch.cat(
        (heightmap, heightmap.index_select(-1, teacher.heightmap_permutation)), dim=0
    )
    height_2b = teacher.height_encoder(paired_heightmap).tanh() * torch.cat(
        (exteroceptive_mask, exteroceptive_mask), dim=0
    )
    actions_2b = teacher.actor(torch.cat((prop_latent, current, height_2b), dim=-1))
    orig_action, mirr_action = actions_2b.chunk(2, dim=0)
    orig_height, mirr_height = height_2b.chunk(2, dim=0)
    return 0.5 * (orig_action + teacher.mirror_action(mirr_action)), torch.stack(
        (orig_height, mirr_height), dim=1
    )


@torch.no_grad()
def teacher_targets(
    teacher: ProofTeacherActor,
    obs_history: Tensor,
    heightmap: Tensor,
    exteroceptive_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """返回教师群投影动作 [B, 12] 与原／镜像高程潜变量 [B, 2, D_h]。"""
    framed = obs_history.reshape(-1, teacher.history_length, teacher.observation_dim)
    paired_obs = torch.cat((framed, teacher.mirror_observation(framed)), dim=0)
    normalized = teacher.normalizer(teacher.flatten_history(paired_obs))
    prop_latent = teacher.prop_encoder(normalized)
    current = normalized.index_select(-1, teacher.current_frame_indices)
    return _teacher_targets_from_features(
        teacher, prop_latent, current, heightmap, exteroceptive_mask
    )


# ---------- 优化器分组 ----------


class OptimizerGroup:
    """组合 Muon（2D 隐藏矩阵）与 AdamW（首尾层／卷积／循环／归一化／偏置），统一单优化器接口。"""

    def __init__(self, optimizers: list[torch.optim.Optimizer]):
        self.optimizers = optimizers

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    @property
    def lr(self) -> float:
        return float(self.optimizers[0].param_groups[0]["lr"])

    def set_lr(self, lr: float) -> None:
        for opt in self.optimizers:
            for group in opt.param_groups:
                group["lr"] = lr

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, opt_state in zip(self.optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(opt_state)


def build_distill_optimizer(
    student: ProofEquivariantRssmStudent, cfg: ProofDistillAlgoCfg
) -> OptimizerGroup:
    """参考 z_rl build_optimizer：仅对 MLP 内部 2D 隐藏权重启用 Muon，其余可训练参数走 AdamW。"""
    device_type = next(student.parameters()).device.type
    fused = device_type == "cuda"
    trainable = [p for p in student.parameters() if p.requires_grad]
    if not cfg.use_muon:
        return OptimizerGroup(
            [
                torch.optim.AdamW(
                    trainable,
                    lr=cfg.learning_rate,
                    weight_decay=cfg.muon_adamw_weight_decay,
                    fused=fused,
                )
            ]
        )
    # 选取各 MLP 内部隐藏层 Linear.weight（排除首尾输入输出层）以及 depth_encoder.projector 隐藏投影矩阵。
    muon_ids: set[int] = set()
    for block, stride in (
        (student.prop_encoder, 3),
        (student.actor, 2),
        (student.log_var_head, 2),
        (student.gate_head, 2),
    ):
        linears = block.network[::stride]
        muon_ids.update(id(layer.weight) for layer in linears[1:-1])
    proj_linears = student.depth_encoder.projector[::2]
    muon_ids.update(id(layer.weight) for layer in proj_linears[:-1])
    muon_params = [p for p in trainable if id(p) in muon_ids]
    adamw_params = [p for p in trainable if id(p) not in muon_ids]
    return OptimizerGroup(
        [
            torch.optim.Muon(
                muon_params, lr=cfg.learning_rate, adjust_lr_fn="match_rms_adamw"
            ),
            torch.optim.AdamW(
                adamw_params,
                lr=cfg.learning_rate,
                weight_decay=cfg.muon_adamw_weight_decay,
                fused=fused,
            ),
        ]
    )


# ---------- 蒸馏 Rollout 缓冲 ----------


class DistillRolloutStorage:
    """时间优先 [T, N, ...] 固定容量 GPU 缓冲，供多 epoch 截断 BPTT 顺序回放。"""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_history_dim: int,
        image_shape: tuple[int, int, int],
        action_dim: int,
        height_latent_dim: int,
        device: torch.device,
        *,
        depth_fp16: bool = True,
        use_bf16: bool = False,
    ):
        self.num_steps = num_steps
        self.num_envs = num_envs
        depth_dtype = (
            (torch.bfloat16 if use_bf16 else torch.float16)
            if depth_fp16
            else torch.float32
        )
        self.obs_history = torch.zeros(
            (num_steps, num_envs, obs_history_dim), dtype=torch.float32, device=device
        )
        self.depth_image = torch.zeros(
            (num_steps, num_envs, *image_shape), dtype=depth_dtype, device=device
        )
        self.depth_valid_mask = torch.zeros(
            (num_steps, num_envs, 1), dtype=torch.float32, device=device
        )
        self.teacher_actions = torch.zeros(
            (num_steps, num_envs, action_dim), dtype=torch.float32, device=device
        )
        self.teacher_latent_2b = torch.zeros(
            (num_steps, num_envs, 2, height_latent_dim),
            dtype=torch.float32,
            device=device,
        )
        self.dones = torch.zeros(
            (num_steps, num_envs, 1), dtype=torch.bool, device=device
        )
        self.camera_updated = [False] * num_steps
        self.step = 0

    def add(
        self,
        obs_history: Tensor,
        depth_image: Tensor,
        depth_valid_mask: Tensor,
        teacher_actions: Tensor,
        teacher_latent_2b: Tensor,
        dones: Tensor,
        *,
        camera_updated: bool = True,
    ) -> None:
        idx = self.step
        self.obs_history[idx].copy_(obs_history)
        self.depth_image[idx].copy_(depth_image)
        self.depth_valid_mask[idx].copy_(depth_valid_mask)
        self.teacher_actions[idx].copy_(teacher_actions)
        self.teacher_latent_2b[idx].copy_(teacher_latent_2b)
        self.dones[idx].copy_(dones.reshape(-1, 1))
        self.camera_updated[idx] = bool(camera_updated)
        self.step = idx + 1

    def clear(self) -> None:
        self.step = 0


# ---------- 在线 DAgger 蒸馏器 ----------


class ProofDistiller:
    """对齐 proof-loco@2cc6875：热身期教师控机＋冻结动作头，热身后在线 DAgger 联合蒸馏。"""

    def __init__(
        self,
        student: ProofEquivariantRssmStudent,
        teacher: ProofTeacherActor,
        storage: DistillRolloutStorage,
        cfg: ProofDistillAlgoCfg,
    ):
        self.student = student
        self.teacher = teacher.eval().requires_grad_(False)
        self.storage = storage
        self.cfg = cfg
        self.device = next(student.parameters()).device
        self.use_bf16 = bool(cfg.use_bf16 and self.device.type == "cuda")
        self.num_updates = 0

        if student.cfg.initialize_from_teacher:
            student.load_from_teacher(teacher)
        student.normalizer.requires_grad_(False)
        if student.cfg.frozen_prop_encoder:
            student.prop_encoder.requires_grad_(False)

        # 在冻结热身头之前注册优化器参数，保证热身结束解冻 actor 时复用同一优化器与动量状态。
        self.optimizer = build_distill_optimizer(student, cfg)
        if cfg.latent_warmup_iterations > 0:
            self._set_head_trainable(False)
        self.rollout_start_state = student.get_recurrent_state()
        self._cached_cnn_latent: Tensor | None = None
        self._cnn_train = self._encode_depth_train
        self._rssm_train = self._rssm_window
        self._heads_warmup = self._heads_and_loss_warmup
        self._heads_dagger = self._heads_and_loss_dagger
        if cfg.compile_distill and self.device.type == "cuda":
            self._cnn_train = compile_kernel(
                self._encode_depth_train, cfg.compile_backend
            )
            self._rssm_train = compile_kernel(self._rssm_window, cfg.compile_backend)
            self._heads_warmup = compile_kernel(
                self._heads_and_loss_warmup, cfg.compile_backend
            )
            self._heads_dagger = compile_kernel(
                self._heads_and_loss_dagger, cfg.compile_backend
            )

    def _set_head_trainable(self, trainable: bool) -> None:
        self.student.actor.requires_grad_(trainable)
        if not self.student.cfg.frozen_prop_encoder:
            self.student.prop_encoder.requires_grad_(trainable)

    @property
    def in_warmup(self) -> bool:
        return self.num_updates < self.cfg.latent_warmup_iterations

    @torch.no_grad()
    def act_and_record(
        self,
        obs_history: Tensor,
        heightmap: Tensor,
        depth_image: Tensor,
        depth_valid_mask: Tensor,
        *,
        camera_updated: bool = True,
        reset_env_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """复用冻结本体与未刷新视觉编码，热身期仅计算教师监督。"""
        self.student.eval()
        if (
            self.student.cfg.initialize_from_teacher
            and self.student.cfg.frozen_prop_encoder
        ):
            prop_latent, current = self.student.encode_proprioception(obs_history)
            t_actions, t_latent_2b = _teacher_targets_from_features(
                self.teacher, prop_latent, current, heightmap, depth_valid_mask
            )
        else:
            t_actions, t_latent_2b = teacher_targets(
                self.teacher, obs_history, heightmap, depth_valid_mask
            )
            if self.in_warmup:
                return t_actions, t_actions, t_latent_2b
            prop_latent, current = self.student.encode_proprioception(obs_history)
        if self.in_warmup:
            return t_actions, t_actions, t_latent_2b
        if camera_updated or self._cached_cnn_latent is None:
            paired_depth = torch.cat((depth_image, depth_image.flip(-1)), dim=0)
            self._cached_cnn_latent = self.student.depth_encoder(paired_depth).float()
        elif reset_env_ids is not None and reset_env_ids.numel() > 0:
            reset_depth = depth_image[reset_env_ids]
            paired_reset = torch.cat((reset_depth, reset_depth.flip(-1)), dim=0)
            indices_2b = torch.cat(
                (reset_env_ids, reset_env_ids + depth_image.shape[0])
            )
            self._cached_cnn_latent[indices_2b] = self.student.depth_encoder(
                paired_reset
            ).float()
        student_actions, _ = self.student.forward_from_features(
            prop_latent, current, self._cached_cnn_latent
        )
        return student_actions, t_actions, t_latent_2b

    def record_step(
        self,
        obs_history: Tensor,
        depth_image: Tensor,
        depth_valid_mask: Tensor,
        teacher_actions: Tensor,
        teacher_latent_2b: Tensor,
        dones: Tensor,
        *,
        camera_updated: bool = True,
    ) -> None:
        self.storage.add(
            obs_history,
            depth_image,
            depth_valid_mask,
            teacher_actions,
            teacher_latent_2b,
            dones,
            camera_updated=camera_updated,
        )
        self.student.reset(dones)

    def _compute_step_loss(
        self,
        actions: Tensor,
        ctx: dict[str, Tensor],
        teacher_actions: Tensor,
        teacher_latent_2b: Tensor,
        depth_valid_mask: Tensor,
        warmup: bool,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        mu, log_var, gate_logits, raw_gate, gate = (
            ctx["mu"],
            ctx["log_var"],
            ctx["gate_logits"],
            ctx["raw_gate"],
            ctx["gate"],
        )
        target_2b = torch.cat((teacher_latent_2b[:, 0], teacher_latent_2b[:, 1]), dim=0)
        gate_target_2b = torch.cat((depth_valid_mask, depth_valid_mask), dim=0)

        mu_loss = F.mse_loss(mu, target_2b)
        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            nll_loss = (
                0.5
                * (target_2b.float() - mu.detach().float()).square()
                * torch.exp(-log_var.float())
                + 0.5 * log_var.float()
            ).mean()
            gate_loss = F.binary_cross_entropy_with_logits(
                gate_logits.float(), gate_target_2b.float()
            )

        total = (
            self.cfg.latent_loss_coef * mu_loss
            + self.cfg.nll_loss_coef * nll_loss
            + self.cfg.gate_loss_coef * gate_loss
        )
        metrics = {
            "loss/mu_latent": mu_loss,
            "loss/nll": nll_loss,
            "loss/gate": gate_loss,
            "distill/teacher_mask_mean": depth_valid_mask.mean(),
            "distill/raw_gate_mean": raw_gate.mean(),
            "distill/gate_open_mean": gate.mean(),
            "distill/log_var_mean": log_var.mean(),
        }
        if not warmup:
            behavior_loss = F.mse_loss(actions, teacher_actions)
            total = total + self.cfg.behavior_loss_coef * behavior_loss
            metrics["loss/behavior"] = behavior_loss
        metrics["loss/total"] = total
        return total, metrics

    def _encode_depth_train(self, paired_depth: Tensor) -> Tensor:
        if not self.use_bf16:
            paired_depth = paired_depth.float()
        with torch.amp.autocast(
            device_type=self.device.type, enabled=self.use_bf16, dtype=torch.bfloat16
        ):
            return self.student.depth_encoder(paired_depth).float()

    def _rssm_window(
        self, prop: Tensor, cnn: Tensor, dones_2b: Tensor, deter: Tensor, stoch: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        mus = []
        for offset in range(prop.shape[0]):
            mu, deter, stoch = self.student.memory.step(
                torch.cat((prop[offset], cnn[offset]), dim=-1), deter, stoch
            )
            mus.append(mu)
            deter = torch.where(dones_2b[offset], 0.0, deter)
            stoch = torch.where(dones_2b[offset], 0.0, stoch)
        return torch.stack(mus), deter, stoch

    def _heads_and_loss_window(
        self,
        prop: Tensor,
        current: Tensor,
        cnn: Tensor,
        mus: Tensor,
        dones_2b: Tensor,
        gate_open: Tensor,
        targets_2b: Tensor,
        masks_2b: Tensor,
        teacher_actions: Tensor,
        warmup: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        length, paired_batch = prop.shape[:2]
        var_input = torch.cat(
            (mus.detach(), cnn.detach(), prop.detach()), dim=-1
        ).flatten(0, 1)
        log_var = (
            self.student.log_var_head(var_input)
            .float()
            .clamp(self.student.log_var_min, self.student.log_var_max)
        )
        log_var = log_var.reshape(length, paired_batch, -1)
        gate_input = torch.cat(
            (prop.detach(), log_var.detach(), mus.detach()), dim=-1
        ).flatten(0, 1)
        gate_logits = (
            self.student.gate_head(gate_input).float().reshape(length, paired_batch, 1)
        )
        raw_gate = torch.sigmoid(gate_logits)
        gates = []
        for offset in range(length):
            gate_open = hysteresis_gate(
                raw_gate[offset],
                gate_open,
                self.student.close_threshold,
                self.student.open_threshold,
            ).detach()
            gates.append(gate_open)
            gate_open = torch.where(dones_2b[offset], False, gate_open)
        gate = torch.stack(gates).float()
        mu_loss = F.mse_loss(mus, targets_2b)
        nll_loss = (
            0.5 * (targets_2b - mus.detach()).square() * torch.exp(-log_var)
            + 0.5 * log_var
        ).mean()
        gate_loss = F.binary_cross_entropy_with_logits(gate_logits, masks_2b)
        total = (
            self.cfg.latent_loss_coef * mu_loss
            + self.cfg.nll_loss_coef * nll_loss
            + self.cfg.gate_loss_coef * gate_loss
        )
        metrics = {
            "loss/mu_latent": mu_loss,
            "loss/nll": nll_loss,
            "loss/gate": gate_loss,
            "distill/teacher_mask_mean": masks_2b.mean(),
            "distill/raw_gate_mean": raw_gate.mean(),
            "distill/gate_open_mean": gate.mean(),
            "distill/log_var_mean": log_var.mean(),
        }
        if not warmup:
            actor_input = torch.cat((prop, current, gate * mus), dim=-1).flatten(0, 1)
            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=self.use_bf16,
                dtype=torch.bfloat16,
            ):
                actions_2b = (
                    self.student.actor(actor_input)
                    .float()
                    .reshape(length, paired_batch, -1)
                )
            original, mirrored = actions_2b.chunk(2, dim=1)
            actions = 0.5 * (original + self.student.mirror_action(mirrored))
            behavior_loss = F.mse_loss(actions, teacher_actions)
            total = total + self.cfg.behavior_loss_coef * behavior_loss
            metrics["loss/behavior"] = behavior_loss
        metrics["loss/total"] = total
        return total * length, gate_open, metrics

    def _heads_and_loss_warmup(self, *args):
        return self._heads_and_loss_window(*args, warmup=True)

    def _heads_and_loss_dagger(self, *args):
        return self._heads_and_loss_window(*args, warmup=False)

    def update(self) -> dict[str, float]:
        """按固定 BPTT 窗口回放，只编码相机刷新帧与稀疏重置样本，保留完整视觉梯度。"""
        warmup = self.in_warmup
        if (
            self.num_updates == self.cfg.latent_warmup_iterations
            and self.cfg.latent_warmup_iterations > 0
        ):
            self._set_head_trainable(True)
        self.student.train()
        self.num_updates += 1
        steps = self.storage.step
        batch = self.storage.num_envs
        length = self.cfg.gradient_length
        normalized_steps, current_steps, prop_steps = [], [], []
        with torch.no_grad():
            for t in range(steps):
                framed = self.storage.obs_history[t].reshape(
                    -1, self.student.history_length, self.student.observation_dim
                )
                paired = torch.cat(
                    (framed, self.student.mirror_observation(framed)), dim=0
                )
                normalized = self.student.normalizer(
                    self.student.flatten_history(paired).float()
                )
                current_steps.append(
                    normalized.index_select(-1, self.student.current_frame_indices)
                )
                if self.student.cfg.frozen_prop_encoder:
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=self.use_bf16,
                        dtype=torch.bfloat16,
                    ):
                        prop_steps.append(self.student.prop_encoder(normalized).float())
                else:
                    normalized_steps.append(normalized)
        current_all = torch.stack(current_steps)
        if self.student.cfg.frozen_prop_encoder:
            prop_all = torch.stack(prop_steps)
        else:
            normalized_all = torch.stack(normalized_steps)

        # 稀疏索引和打包图像在各 epoch 共享；CNN 输出随每次优化器更新重新计算。
        plans = []
        for start in range(0, steps, length):
            end = min(start + length, steps)
            refresh_offsets, sparse_entries, sparse_depths = [], [], []
            sparse_offset = 0
            for offset in range(end - start):
                if offset == 0 or self.storage.camera_updated[start + offset]:
                    refresh_offsets.append(offset)
                else:
                    reset_ids = (
                        self.storage.dones[start + offset - 1, :, 0].nonzero().flatten()
                    )
                    count = reset_ids.numel()
                    if count > 0:
                        sparse_depths.append(
                            self.storage.depth_image[start + offset, reset_ids]
                        )
                        indices_2b = torch.cat((reset_ids, reset_ids + batch))
                        sparse_entries.append(
                            (offset, indices_2b, sparse_offset, count)
                        )
                        sparse_offset += count
            sparse_input = None
            if sparse_depths:
                sparse_depth = torch.cat(sparse_depths)
                sparse_input = torch.cat((sparse_depth, sparse_depth.flip(-1)), dim=0)
            plans.append(
                (
                    start,
                    end,
                    refresh_offsets,
                    sparse_entries,
                    sparse_input,
                    sparse_offset,
                )
            )
        dones_all = torch.cat(
            (self.storage.dones[:steps], self.storage.dones[:steps]), dim=1
        )
        targets_all = torch.cat(
            (
                self.storage.teacher_latent_2b[:steps, :, 0],
                self.storage.teacher_latent_2b[:steps, :, 1],
            ),
            dim=1,
        )
        masks_all = torch.cat(
            (
                self.storage.depth_valid_mask[:steps],
                self.storage.depth_valid_mask[:steps],
            ),
            dim=1,
        )
        hidden, initial_gate = self.rollout_start_state
        if hidden is None:
            initial_deter = current_all.new_zeros(
                2 * batch, self.student.memory.deter_dim
            )
            initial_stoch = current_all.new_zeros(
                2 * batch, self.student.memory.stoch_dim
            )
        else:
            initial_deter, initial_stoch = hidden
        if initial_gate is None:
            initial_gate = torch.zeros(
                (2 * batch, 1), dtype=torch.bool, device=self.device
            )
        heads = self._heads_warmup if warmup else self._heads_dagger
        metric_sums: dict[str, Tensor] = {}
        grad_norm_sum = torch.zeros((), device=self.device)
        grad_steps = 0
        for _ in range(self.cfg.num_learning_epochs):
            deter, stoch, gate_open = initial_deter, initial_stoch, initial_gate
            for (
                start,
                end,
                refresh_offsets,
                sparse_entries,
                sparse_input,
                sparse_count,
            ) in plans:
                refresh_latents = []
                for offset in refresh_offsets:
                    depth = self.storage.depth_image[start + offset]
                    paired_depth = torch.cat((depth, depth.flip(-1)), dim=0)
                    refresh_latents.append(self._cnn_train(paired_depth))
                sparse_latents = {}
                if sparse_input is not None:
                    sparse_all = self._encode_depth_train(sparse_input)
                    for offset, indices, begin, count in sparse_entries:
                        values = torch.cat(
                            (
                                sparse_all[begin : begin + count],
                                sparse_all[
                                    sparse_count + begin : sparse_count + begin + count
                                ],
                            ),
                            dim=0,
                        )
                        sparse_latents[offset] = (indices, values)
                refresh_map = dict(zip(refresh_offsets, refresh_latents, strict=True))
                cnn_steps = []
                for offset in range(end - start):
                    if offset in refresh_map:
                        cnn_steps.append(refresh_map[offset])
                    elif offset in sparse_latents:
                        indices, values = sparse_latents[offset]
                        cnn_steps.append(cnn_steps[-1].index_put((indices,), values))
                    else:
                        cnn_steps.append(cnn_steps[-1])
                cnn = torch.stack(cnn_steps)
                if self.student.cfg.frozen_prop_encoder:
                    prop = prop_all[start:end]
                else:
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=self.use_bf16,
                        dtype=torch.bfloat16,
                    ):
                        prop = self.student.prop_encoder(
                            normalized_all[start:end].flatten(0, 1)
                        ).float()
                    prop = prop.reshape(end - start, 2 * batch, -1)
                mus, deter, stoch = self._rssm_train(
                    prop, cnn, dones_all[start:end], deter, stoch
                )
                loss, gate_open, metrics = heads(
                    prop,
                    current_all[start:end],
                    cnn,
                    mus,
                    dones_all[start:end],
                    gate_open,
                    targets_all[start:end],
                    masks_all[start:end],
                    self.storage.teacher_actions[start:end],
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    self.student.parameters(), self.cfg.max_grad_norm
                )
                self.optimizer.step()
                deter, stoch, gate_open = (
                    deter.detach(),
                    stoch.detach(),
                    gate_open.detach(),
                )
                grad_norm_sum = grad_norm_sum + grad_norm.detach().float()
                grad_steps += 1
                for key, value in metrics.items():
                    weighted = value.detach().float() * (end - start)
                    metric_sums[key] = (
                        weighted
                        if key not in metric_sums
                        else metric_sums[key] + weighted
                    )
        self.rollout_start_state = ((deter.clone(), stoch.clone()), gate_open.clone())
        self.student.reset(recurrent_state=self.rollout_start_state)
        self._cached_cnn_latent = None
        self.storage.clear()
        result = {
            key: (value / (steps * self.cfg.num_learning_epochs)).item()
            for key, value in metric_sums.items()
        }
        result["distill/grad_norm"] = (grad_norm_sum / grad_steps).item()
        result["distill/warmup"] = float(warmup)
        result["distill/learning_rate"] = self.optimizer.lr
        return result

    def state_dict(self) -> dict:
        return {
            "format": STUDENT_MODEL_ID,
            "student": self.student.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, checkpoint: dict, *, load_optimizer: bool = True) -> None:
        if checkpoint["format"] != STUDENT_MODEL_ID:
            raise ValueError(
                f"Incompatible PROOF depth student checkpoint format: {checkpoint['format']}"
            )
        self.student.load_state_dict(checkpoint["student"], strict=True)
        self._cached_cnn_latent = None
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.optimizer.set_lr(self.cfg.learning_rate)
            self.num_updates = int(checkpoint["num_updates"])
        if self.cfg.latent_warmup_iterations > 0:
            self._set_head_trainable(
                self.num_updates >= self.cfg.latent_warmup_iterations
            )

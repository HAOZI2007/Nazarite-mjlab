# Copyright (c) 2026-2027 zh
"""内容：拟合物理模型与价值目标，以想象回报和真实速度监督更新策略。"""

import math
from contextlib import contextmanager, nullcontext
from copy import copy

import torch
from torch import nn

from .compilation import compile_kernel
from .config import ExecutionConfig
from .imagine import Imagination
from .optim import MuonAdam


@contextmanager
def frozen(*modules):
    parameters = [parameter for module in modules for parameter in module.parameters()]
    previous = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, enabled in zip(parameters, previous):
            parameter.requires_grad_(enabled)


def clip_gradients(parameters, norm: float, element: float | None = None):
    parameters = list(parameters)
    value = nn.utils.clip_grad_norm_(parameters, norm)
    if element is not None:
        gradients = [
            parameter.grad for parameter in parameters if parameter.grad is not None
        ]
        if gradients:
            torch._foreach_clamp_min_(gradients, -element)
            torch._foreach_clamp_max_(gradients, element)
    return value


def _step_if_finite(optimizer, finite):
    """按优化器执行模式跳过非有限更新，组合优化器同时保护两套状态。"""
    if isinstance(optimizer, MuonAdam):
        optimizer.step(ok=finite)
    elif optimizer.param_groups[0]["fused"]:
        optimizer.found_inf = (~finite).float()
        try:
            optimizer.step()
        finally:
            optimizer.found_inf = None
    elif bool(finite):
        optimizer.step()


class Learner:
    _counter_names = (
        "actor_updates",
        "model_updates",
        "critic_updates",
        "nonfinite_steps",
        "student_updates",
    )

    def __init__(self, task, actor, model, critic, config, execution=None):
        self.task, self.actor, self.model, self.critic, self.config = (
            task,
            actor,
            model,
            critic,
            config,
        )
        self.execution = copy(execution) if execution is not None else ExecutionConfig()
        self._device_counts = torch.zeros(
            len(self._counter_names),
            dtype=torch.int64,
            device=next(model.parameters()).device,
        )
        self.reset_policy_optimizers()
        self.model_optimizer = self._make_optimizer("model")
        self.imagination = {
            teacher: Imagination(task, actor, model, critic, config, teacher=teacher)
            for teacher in (True, False)
        }
        self.critic_loss_kernel = (
            compile_kernel(self._critic_loss, config.compile_backend)
            if config.compile_imagination
            else self._critic_loss
        )
        self.critic_features_kernel = (
            compile_kernel(self._critic_features, config.compile_backend)
            if config.compile_imagination
            else self._critic_features
        )
        self.actor_updates = 0
        self.model_updates = 0
        self.critic_updates = 0
        self.nonfinite_steps = 0
        self.lr_multiplier = 1.0
        self.ramp_start = 0
        self.actor_frozen_until = 0
        self.policy_start = config.warmup_iterations

    # 恢复代码按字段赋值时沿用设备存储，热路径只在日志或保存边界读取。
    @property
    def actor_updates(self):
        return self._device_counts[0]

    @actor_updates.setter
    def actor_updates(self, value):
        self._device_counts[0].copy_(
            torch.as_tensor(value, device=self._device_counts.device)
        )

    @property
    def model_updates(self):
        return self._device_counts[1]

    @model_updates.setter
    def model_updates(self, value):
        self._device_counts[1].copy_(
            torch.as_tensor(value, device=self._device_counts.device)
        )

    @property
    def critic_updates(self):
        return self._device_counts[2]

    @critic_updates.setter
    def critic_updates(self, value):
        self._device_counts[2].copy_(
            torch.as_tensor(value, device=self._device_counts.device)
        )

    @property
    def nonfinite_steps(self):
        return self._device_counts[3]

    @nonfinite_steps.setter
    def nonfinite_steps(self, value):
        self._device_counts[3].copy_(
            torch.as_tensor(value, device=self._device_counts.device)
        )

    @property
    def student_updates(self):
        return self._device_counts[4]

    @student_updates.setter
    def student_updates(self, value):
        self._device_counts[4].copy_(
            torch.as_tensor(value, device=self._device_counts.device)
        )

    def _make_optimizer(self, name, *, capturable=False):
        """按网络职责选择PartyMimic分组；critic始终使用Adam。"""
        cfg, module = self.config, getattr(self, name)
        kind = (
            cfg.actor_optimizer
            if name == "actor"
            else cfg.wm_optimizer
            if name == "model"
            else "adam"
        )
        betas = (0.9, 0.95) if name == "actor" else (0.9, 0.999)
        # 关闭时沿用原默认自动选择foreach；显式False会改为单张量更新。
        fused = True if self.execution.fused_adam else None
        if kind == "muon_adam":
            if name == "actor":
                module = nn.ModuleList([module.actor, module.teacher_encoder])
            return MuonAdam(
                module,
                [module] if name == "actor" else [module.net],
                cfg.learning_rate,
                betas=betas,
                fused=fused,
                capturable=capturable,
                io=name == "actor",
                weight_decay=cfg.muon_weight_decay,
            )
        parameters = list(
            module.policy_parameters() if name == "actor" else module.parameters()
        )
        rate = (
            torch.tensor(cfg.learning_rate, device=parameters[0].device)
            if capturable
            else cfg.learning_rate
        )
        return torch.optim.Adam(
            parameters, lr=rate, betas=betas, fused=fused, capturable=capturable
        )

    def reset_policy_optimizers(self):
        """重建策略和价值优化器；世界模型优化器由其独立生命周期管理。"""
        self.actor_optimizer = self._make_optimizer("actor")
        self.critic_optimizer = self._make_optimizer("critic")
        self.student_optimizer = torch.optim.Adam(
            self.actor.encoder.parameters(),
            lr=self.config.student_learning_rate,
            fused=True if self.execution.fused_adam else None,
        )

    def schedule(self, iteration: int):
        """策略斜率从冻结结束、预热结束和回滚点三者最晚处起算。"""
        cfg = self.config
        progress = min(1.0, iteration / cfg.lr_decay_iterations)
        rate = cfg.learning_rate * (
            cfg.lr_final_frac
            + (1 - cfg.lr_final_frac) * 0.5 * (1 + math.cos(math.pi * progress))
        )
        rate *= self.lr_multiplier
        start = max(self.ramp_start, self.actor_frozen_until, self.policy_start)
        ramp = min(1.0, max(0.0, iteration - start) / max(1, cfg.actor_ramp_iterations))
        for group in self.actor_optimizer.param_groups:
            group["lr"] = rate * cfg.actor_lr_scale * ramp
        for optimizer in (self.model_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = rate

    def fit_model(self, window):
        self.model_optimizer.zero_grad(set_to_none=True)
        loss = self.model.loss(window)
        loss.backward()
        gradient = clip_gradients(self.model.parameters(), self.config.grad_clip)
        finite = torch.isfinite(gradient)
        _step_if_finite(self.model_optimizer, finite)
        self.model_updates.add_(finite)
        self.nonfinite_steps.add_(~finite)
        return {
            "wm_loss": loss.detach(),
            "wm_grad_norm": gradient.detach(),
            "wm_valid_steps": window.valid.sum(),
            "wm_skipped": (~finite).float(),
        }

    def _critic_loss(self, normalized_features, targets):
        return (
            (self.critic.net(normalized_features).squeeze(-1) - targets).square().mean()
        )

    def _critic_features(self, features):
        # 与原损失内归一化使用相同编译舍入边界，避免eager除法改变BF16截断结果。
        normalized = self.critic.normalizer(features)
        return normalized.bfloat16() if self.critic.net.use_bf16 else normalized

    def _fit_critic(self, features, targets, *, timing=None):
        """以固定想象目标拟合价值网络，保留尾批与分批累积语义。"""
        cfg = self.config
        critic, optimizer = self.critic, self.critic_optimizer
        with timing.section("critic_prepare") if timing is not None else nullcontext():
            critic.normalizer.update(features)
            # 统计在本轮各epoch内冻结，归一化及首层输入舍入只计算一次。
            normalized_features = self.critic_features_kernel(features)
            losses, flags = [], []
            minibatch = features.shape[0] // cfg.critic_minibatches
        with timing.section("critic_update") if timing is not None else nullcontext():
            for _ in range(cfg.critic_epochs):
                indices = torch.randperm(features.shape[0], device=features.device)
                # 参考按整除的小批宽度取片，余数不参与本轮critic监督。
                for index in range(cfg.critic_minibatches):
                    selected = indices[index * minibatch : (index + 1) * minibatch]
                    optimizer.zero_grad(set_to_none=True)
                    value_loss = features.new_zeros(())
                    for part in selected.split(self.execution.critic_microbatch):
                        partial_loss = self.critic_loss_kernel(
                            normalized_features[part], targets[part]
                        )
                        weighted_loss = partial_loss * (part.numel() / selected.numel())
                        weighted_loss.backward()
                        value_loss += weighted_loss.detach()
                        del partial_loss, weighted_loss
                    gradient = clip_gradients(critic.parameters(), cfg.grad_clip)
                    finite = torch.isfinite(gradient)
                    _step_if_finite(optimizer, finite)
                    flags.append(finite)
                    losses.append(value_loss)
            updates = torch.stack(flags).sum()
            skipped = cfg.critic_epochs * cfg.critic_minibatches - updates
            value_loss = torch.stack(losses).mean()
        return value_loss, skipped, updates, minibatch

    def _distill_student(self, seed):
        """Query the teacher on states actually visited by the blind student."""
        cfg = self.config
        actor = self.actor
        with torch.no_grad():
            target = actor.teacher_latent(self.task.privileged(seed.state))
            target_velocity = self.task.body_linear_velocity(seed.state)
        self.student_optimizer.zero_grad(set_to_none=True)
        latent, velocity, weights = actor.student_encoding(seed.history)
        latent_loss = (latent - target).square().mean()
        velocity_error = (velocity - target_velocity).square().mean(dim=0)
        velocity_loss = velocity_error.mean()
        usage = weights.mean(dim=0)
        balance = (usage - 1.0 / usage.numel()).square().mean()
        loss = (
            latent_loss
            + cfg.velocity_loss_coef * velocity_loss
            + cfg.student_balance_coef * balance
        )
        loss.backward()
        gradient = clip_gradients(
            actor.encoder.parameters(), cfg.grad_clip, cfg.grad_clip_element
        )
        finite = torch.isfinite(loss) & torch.isfinite(gradient)
        _step_if_finite(self.student_optimizer, finite)
        self.student_updates.add_(finite)
        self.nonfinite_steps.add_(~finite)
        return {
            "cts/latent_loss": latent_loss.detach(),
            "cts/balance_loss": balance.detach(),
            "cts/student_loss": loss.detach(),
            "cts/student_skipped": (~finite).float(),
            "velocity_loss": velocity_loss.detach(),
            "velocity_rmse": velocity_loss.detach().sqrt(),
            **{
                f"velocity_rmse_{axis}": error.detach().sqrt()
                for axis, error in zip("xyz", velocity_error, strict=True)
            },
            **{
                f"cts/expert_{i}_usage": value.detach() for i, value in enumerate(usage)
            },
        }

    def improve(self, teacher_seed, student_seed, *, freeze_actor=False, timing=None):
        """Optimize imagined return per role, then distill on real student seeds."""
        cfg = self.config
        metrics = {}
        feature_batches, target_batches = [], []
        with timing.section("actor_update") if timing is not None else nullcontext():
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.model_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)
            self.student_optimizer.zero_grad(set_to_none=True)
            # Freeze weights only, retaining the state/history Jacobians across imagined steps.
            with frozen(self.model, self.critic, self.actor.encoder):
                for teacher, seed in ((True, teacher_seed), (False, student_seed)):
                    role = "teacher" if teacher else "student"
                    imagination = self.imagination[teacher]
                    batch = seed.history.shape[0]
                    with torch.set_grad_enabled(not freeze_actor):
                        for start in range(0, batch, self.execution.imag_microbatch):
                            part = seed.index(
                                slice(start, start + self.execution.imag_microbatch)
                            )
                            weight = part.history.shape[0] / batch
                            data = imagination.rollout(part)
                            control = -data.objective.mean()
                            if not freeze_actor:
                                (0.5 * weight * control).backward()
                            features = data.features[:, :-1].flatten(0, 1)
                            targets = imagination.lambda_returns(data).flatten()
                            feature_batches.append(features)
                            target_batches.append(targets)
                            values = {
                                f"cts/{role}_objective": -control.detach(),
                                "control_loss": 0.5 * control.detach(),
                                "imagination/survival_h": 0.5
                                * data.survival.detach().mean(),
                                "imagination/discounted_reward": 0.5
                                * data.discounted_reward.detach().mean(),
                                "imagination/bootstrap": 0.5
                                * data.bootstrap.detach().mean(),
                                "imagination/reward": 0.5 * data.rewards.mean(),
                            }
                            for name, value in values.items():
                                metrics[name] = metrics.get(name, 0) + weight * value
                            del data, control, values
                if not freeze_actor:
                    gradient = clip_gradients(
                        self.actor.policy_parameters(),
                        cfg.grad_clip,
                        cfg.grad_clip_element,
                    )
                    finite = torch.isfinite(gradient) & torch.isfinite(
                        metrics["control_loss"]
                    )
                    _step_if_finite(self.actor_optimizer, finite)
                    self.actor_updates.add_(finite)
                    self.nonfinite_steps.add_(~finite)
                    metrics.update(
                        control_grad_norm=gradient.detach(),
                        control_skipped=(~finite).float(),
                    )
            metrics["actor_loss"] = metrics["control_loss"]

        features, targets = torch.cat(feature_batches), torch.cat(target_batches)
        del feature_batches, target_batches
        value_loss, skipped, updates, minibatch = self._fit_critic(
            features, targets, timing=timing
        )
        self.critic_updates.add_(updates)
        metrics.update(
            critic_loss=value_loss,
            critic_skipped=skipped,
            critic_minibatch=minibatch,
            **{"cts/student_updates_total": self.student_updates},
        )
        if not freeze_actor:
            with (
                timing.section("student_distillation")
                if timing is not None
                else nullcontext()
            ):
                metrics.update(self._distill_student(student_seed))
        return metrics

    def state_dict(self):
        state = {
            "actor": self.actor_optimizer.state_dict(),
            "model": self.model_optimizer.state_dict(),
            "critic": self.critic_optimizer.state_dict(),
            "student": self.student_optimizer.state_dict(),
        }
        state.update(
            zip(self._counter_names, self._device_counts.detach().cpu().tolist())
        )
        return state

    def load_optimizer_state_dict(self, name, data):
        """沿用当前融合执行选项，加载原步数、动量和其余优化器参数。"""
        optimizer = getattr(self, name + "_optimizer")
        if isinstance(optimizer, MuonAdam):
            optimizer.load_state_dict(data)
            return
        # 必须在加载前覆盖：PyTorch据此把fused Adam的step张量放到参数设备。
        fused = True if self.execution.fused_adam else None
        state = {
            **data,
            "param_groups": [
                {**group, "fused": fused, "capturable": False, "lr": float(group["lr"])}
                for group in data["param_groups"]
            ],
        }
        optimizer.load_state_dict(state)
        if not fused:
            # PyTorch加载时保留非捕获step原设备，跨GPU/CPU恢复须回到普通Adam的CPU计数。
            for saved in optimizer.state.values():
                saved["step"] = saved["step"].cpu()

    def load_state_dict(self, data):
        for name in ("actor", "model", "critic", "student"):
            self.load_optimizer_state_dict(name, data[name])
        for name in self._counter_names:
            setattr(self, name, data[name])

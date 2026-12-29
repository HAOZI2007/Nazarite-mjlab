# Copyright (c) 2026-2027 zh
"""内容：拟合物理模型与价值目标，以想象回报和真实速度监督更新策略。"""

import math
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from .compilation import compile_kernel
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
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.grad.clamp_(-element, element)
    return value


class Learner:
    _counter_names = (
        "actor_updates",
        "model_updates",
        "critic_updates",
        "event_updates",
    )

    def __init__(self, task, actor, model, critic, event_head, config, execution):
        self.task, self.actor, self.model, self.critic, self.config = (
            task,
            actor,
            model,
            critic,
            config,
        )
        self.event_head = event_head
        self.execution = execution
        self._device_counts = torch.zeros(
            4, dtype=torch.int64, device=next(model.parameters()).device
        )
        self.actor_optimizer = self._make_optimizer("actor")
        self.critic_optimizer = self._make_optimizer("critic")
        self.model_optimizer = self._make_optimizer("model")
        self.event_optimizer = self._make_optimizer("event")
        self.imagination = Imagination(task, actor, model, critic, event_head, config)
        self.event_loss_kernel = (
            compile_kernel(self._event_loss, config.compile_backend)
            if self.execution.wm_compile
            else self._event_loss
        )
        self.critic_loss_kernel = (
            compile_kernel(self._critic_loss, config.compile_backend)
            if config.compile_imagination
            else self._critic_loss
        )
        self.actor_updates = 0
        self.model_updates = 0
        self.critic_updates = 0
        self.event_updates = 0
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
    def event_updates(self):
        return self._device_counts[3]

    @event_updates.setter
    def event_updates(self, value):
        self._device_counts[3].copy_(
            torch.as_tensor(value, device=self._device_counts.device)
        )

    def _make_optimizer(self, name, *, capturable=False):
        """按网络职责选择PartyMimic分组；critic始终使用Adam。"""
        cfg, module = (
            self.config,
            self.event_head if name == "event" else getattr(self, name),
        )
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

    def schedule(self, iteration: int):
        """策略斜率从冻结结束和预热结束两者最晚处起算。"""
        cfg = self.config
        progress = min(1.0, iteration / cfg.lr_decay_iterations)
        rate = cfg.learning_rate * (
            cfg.lr_final_frac
            + (1 - cfg.lr_final_frac) * 0.5 * (1 + math.cos(math.pi * progress))
        )
        start = max(self.actor_frozen_until, self.policy_start)
        ramp = min(1.0, max(0.0, iteration - start) / cfg.actor_ramp_iterations)
        for group in self.actor_optimizer.param_groups:
            group["lr"] = rate * cfg.actor_lr_scale * ramp
        for optimizer in (
            self.model_optimizer,
            self.critic_optimizer,
            self.event_optimizer,
        ):
            for group in optimizer.param_groups:
                group["lr"] = rate

    def _event_loss(self, state, action, label):
        inputs = self.model.input_norm(self.task.model_input(state, action)).detach()
        return F.binary_cross_entropy_with_logits(self.event_head(inputs), label)

    def fit_model(self, window, transition):
        self.model_optimizer.zero_grad(set_to_none=True)
        loss = self.model.loss(window)
        loss.backward()
        gradient = clip_gradients(self.model.parameters(), self.config.grad_clip)
        self.model_optimizer.step()
        self.model_updates.add_(1)
        self.event_optimizer.zero_grad(set_to_none=True)
        event_loss = self.event_loss_kernel(*transition)
        event_loss.backward()
        event_gradient = clip_gradients(
            self.event_head.parameters(), self.config.grad_clip
        )
        self.event_optimizer.step()
        self.event_updates.add_(1)
        return {
            "wm_loss": loss.detach(),
            "wm_grad_norm": gradient.detach(),
            "wm_valid_steps": window.valid.sum(),
            "event_head_loss": event_loss.detach(),
            "event_head_grad_norm": event_gradient.detach(),
        }

    def _critic_loss(self, features, targets):
        return (self.critic(features) - targets).square().mean()

    def _fit_critic(self, features, targets, *, timing=None):
        """以固定想象目标拟合价值网络，保留尾批与分批累积语义。"""
        cfg = self.config
        critic, optimizer = self.critic, self.critic_optimizer
        with timing.section("critic_prepare") if timing is not None else nullcontext():
            critic.normalizer.update(features)
            losses = []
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
                            features[part], targets[part]
                        )
                        weighted_loss = partial_loss * (part.numel() / selected.numel())
                        weighted_loss.backward()
                        value_loss += weighted_loss.detach()
                        del partial_loss, weighted_loss
                    clip_gradients(critic.parameters(), cfg.grad_clip)
                    optimizer.step()
                    losses.append(value_loss)
        return (
            torch.stack(losses).mean(),
            cfg.critic_epochs * cfg.critic_minibatches,
            minibatch,
        )

    def improve(self, seed, *, freeze_actor=False, timing=None):
        cfg = self.config
        batch = seed.history.shape[0]
        with timing.section("actor_update") if timing is not None else nullcontext():
            self.actor_optimizer.zero_grad(set_to_none=True)
            feature_batches, target_batches = [], []
            metrics = {
                name: seed.history.new_zeros(())
                for name in (
                    "control_loss",
                    "velocity_loss",
                    "actor_loss",
                    "imagination/survival_h",
                    "imagination/discounted_reward",
                    "imagination/bootstrap",
                    "imagination/reward",
                )
            }
            velocity_mse_axes = seed.history.new_zeros(3)
            with frozen(self.model, self.critic, self.event_head):
                # 转换在策略图内执行，每次重放读取本轮监督后的参数，所有微批和想象步共用。
                weights = self.model.frozen_weights() if self.model.use_bf16 else None
                for start in range(0, batch, self.execution.imag_microbatch):
                    end = min(start + self.execution.imag_microbatch, batch)
                    weight = (end - start) / batch
                    part = seed.index(slice(start, end))
                    data = self.imagination.rollout(part, weights)
                    targets = self.imagination.lambda_returns(data)
                    control_loss = -data.objective.mean()
                    velocity = (
                        data.initial_velocity
                        if self.execution.actor_bf16
                        else self.actor.encode(part.history)[1]
                    )
                    target_velocity = self.task.body_linear_velocity(
                        part.state
                    ).detach()
                    velocity_error = (velocity - target_velocity).square()
                    velocity_loss = velocity_error.mean()
                    loss = control_loss + cfg.velocity_loss_coef * velocity_loss
                    (loss * weight).backward()
                    feature_batches.append(data.features[:, :-1].flatten(0, 1).detach())
                    target_batches.append(targets.flatten().detach())
                    velocity_mse_axes += velocity_error.detach().mean(0) * weight
                    values = {
                        "control_loss": control_loss.detach(),
                        "velocity_loss": velocity_loss.detach(),
                        "actor_loss": loss.detach(),
                        "imagination/survival_h": data.survival.detach().mean(),
                        "imagination/discounted_reward": data.discounted_reward.detach().mean(),
                        "imagination/bootstrap": data.bootstrap.detach().mean(),
                        "imagination/reward": data.rewards.mean(),
                    }
                    for name, value in values.items():
                        metrics[name] = metrics[name] + value * weight
                    del (
                        data,
                        targets,
                        loss,
                        control_loss,
                        velocity_loss,
                        velocity_error,
                        velocity,
                        target_velocity,
                        values,
                        part,
                    )
                del weights
                metrics["velocity_rmse"] = velocity_mse_axes.mean().sqrt()
                for axis, value in zip(("x", "y", "z"), velocity_mse_axes.sqrt()):
                    metrics[f"velocity_rmse_{axis}"] = value
                parameters = self.actor.policy_parameters()
                gradient = clip_gradients(
                    parameters, cfg.grad_clip, cfg.grad_clip_element
                )
                if not freeze_actor:
                    self.actor_optimizer.step()
                    self.actor_updates.add_(1)
            features = torch.cat(feature_batches)
            targets = torch.cat(target_batches)
            del feature_batches, target_batches
        value_loss, updates, minibatch = (
            self._fit_critic(features, targets)
            if timing is None
            else self._fit_critic(features, targets, timing=timing)
        )
        self.critic_updates.add_(updates)
        metrics.update(
            {
                "control_grad_norm": gradient.detach(),
                "critic_loss": value_loss,
                "control_learning_rate": self.actor_optimizer.param_groups[0]["lr"],
                "execution/imag_batch": batch,
                "execution/imag_microbatch": min(batch, self.execution.imag_microbatch),
                "execution/critic_microbatch": min(
                    self.execution.critic_microbatch, minibatch
                ),
            }
        )
        return metrics

    def state_dict(self):
        state = {
            "actor": self.actor_optimizer.state_dict(),
            "model": self.model_optimizer.state_dict(),
            "critic": self.critic_optimizer.state_dict(),
            "event": self.event_optimizer.state_dict(),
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
        for name in ("actor", "model", "critic", "event"):
            self.load_optimizer_state_dict(name, data[name])
        for name in self._counter_names:
            setattr(self, name, data[name])

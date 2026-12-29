# Copyright (c) 2026-2027 zh
"""内容：为真实采集提供外部策略驱动，包含MoE-CTS策略和历史MLP策略。"""

from __future__ import annotations

from pathlib import Path

import torch

from nazarite.config.robot_config.xz2_cfg import XZ2_INIT_STATE

from ..mdp.state_spec import JOINT_NAMES

# 可选的 45 维 CTS 驱动必须采用 XZ2 关节顺序和标定站姿。
_ANGULAR_SCALE = 0.25
_JOINT_VELOCITY_SCALE = 0.05
_COMMAND_SCALE = (2.0, 2.0, 0.25)
_TERM_DIMS = (3, 3, 3, 12, 12, 12)
_HISTORY_LENGTH = 5
_PRETRAINED_ACTION_SCALE = 0.25
_PRETRAINED_DEFAULT = tuple(XZ2_INIT_STATE.joint_pos[name] for name in JOINT_NAMES)


class MoeCtsDriver:
    """把预训练MoE-CTS策略当作地形数据来源，输出本项目的未缩放动作。

    导出文件自带 batch=1 环形历史，无法批量驱动；这里绕过其 forward，直接调用
    子模块并自行维护批量历史，避免逐环境拷贝策略状态。
    """

    def __init__(self, path, num_envs, default_joint_pos, action_scales, device):
        # ScriptModule 不支持 requires_grad_；torch.jit.load 的推理模块本身不累计梯度。
        policy = torch.jit.load(str(Path(path)), map_location=device).eval()
        self.policy, self.device, self.num_envs = policy, torch.device(device), num_envs
        width = sum(_TERM_DIMS)
        self.history = torch.zeros(num_envs, _HISTORY_LENGTH, width, device=device)
        # 预训练策略接受的是它自己的原始输出动作，不是本项目换算后的动作，必须单独保存。
        self.last = torch.zeros(num_envs, len(JOINT_NAMES), device=device)
        self.pretrained_default = torch.tensor(_PRETRAINED_DEFAULT, device=device)
        self.our_default = default_joint_pos.detach().reshape(-1).clone()
        self.our_scale = torch.tensor(
            [
                action_scales[name]
                for _ in range(4)
                for name in ("hip", "thigh", "shank")
            ],
            device=device,
        )
        self.command_scale = torch.tensor(_COMMAND_SCALE, device=device)
        # 历史与当前帧均使用预训练产物自身的归一化。
        self.normalizer = policy.normalizer

    @torch.no_grad()
    def act(self, observation):
        """observation 为本项目45维本体观测，顺序角速度、重力、命令、关节位置、关节速度、动作。"""
        angular, gravity = observation[:, 0:3], observation[:, 3:6]
        joint_pos, joint_vel = observation[:, 9:21], observation[:, 21:33]
        command = observation[:, 6:9]
        # 本项目关节位置相对自身默认角；预训练策略期望相对它自己的默认角。
        relative_joint_pos = joint_pos + self.our_default - self.pretrained_default
        frame = torch.cat(
            (
                angular * _ANGULAR_SCALE,
                gravity,
                command * self.command_scale,
                relative_joint_pos,
                joint_vel * _JOINT_VELOCITY_SCALE,
                self.last,
            ),
            -1,
        )
        self.history = torch.cat((self.history[:, 1:], frame.unsqueeze(1)), dim=1)
        history = self.history.flatten(1)
        history, frame = self.normalizer(history), self.normalizer(frame)
        # MoE-CTS 编码器忽略第二路无命令输入，但导出签名要求显式提供。
        latent, _ = self.policy.student_moe_encoder(history, history)
        raw = self.policy.actor(torch.cat((latent, frame), -1))
        self.last = raw
        target = self.pretrained_default + _PRETRAINED_ACTION_SCALE * raw
        return (target - self.our_default) / self.our_scale

    @torch.no_grad()
    def reset(self, done):
        """回合结束时清空历史，使新回合从当前帧重新累积。"""
        if done.any():
            self.history[done] = 0
            self.last[done] = 0


class ActorDriver:
    """把已有PROOF教师策略作为数据来源，保存专家自己的历史而不参与策略更新。"""

    def __init__(self, path, device):
        from .checkpoints import checkpoint_actor

        checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
        self.actor, _ = checkpoint_actor(checkpoint)
        self.actor = self.actor.to(device)
        self.history = None
        self.fresh = None

    @torch.no_grad()
    def act(self, observation, heightmap, mask):
        if self.history is None:
            self.history = observation[:, None].repeat(1, self.actor.history_length, 1)
            self.fresh = torch.zeros(
                observation.shape[0], dtype=torch.bool, device=observation.device
            )
        else:
            history = torch.cat((self.history[:, 1:], observation[:, None]), 1)
            self.history = torch.where(
                self.fresh[:, None, None],
                observation[:, None].expand_as(history),
                history,
            )
            self.fresh.zero_()
        return self.actor(self.history, heightmap, mask)

    def reset(self, done):
        """专家回合结束后，用新回合首帧填满其历史。"""
        if self.fresh is not None:
            self.fresh.logical_or_(done)

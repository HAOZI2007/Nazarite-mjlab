# Copyright (c) 2026-2027 zh
"""内容：将SuperMimic算法接入已实现的MoE Actor和Critic网络。"""

from importlib import import_module


_actor_critic = import_module(
    "nazarite.NZ-tasks.SuperMimic-Moe.common.rl.SuperMimic-Moe.modules.actor_critic"
)

Critic = _actor_critic.Critic
Mlp = _actor_critic.MLP
MoeActor = _actor_critic.MoeActor
make_actor = _actor_critic.make_actor

__all__ = ["Critic", "Mlp", "MoeActor", "make_actor"]

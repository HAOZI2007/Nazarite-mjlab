# Copyright (c) 2026-2027 zh
"""内容：将SuperMimic算法接入已实现的MoE Actor和Critic网络。"""

from ..rl.moe.modules.actor_critic import MLP as Mlp
from ..rl.moe.modules.actor_critic import Critic, MoeActor, make_actor

__all__ = ["Critic", "Mlp", "MoeActor", "make_actor"]

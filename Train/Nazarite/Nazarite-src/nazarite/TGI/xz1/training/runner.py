"""MJLab runner that delegates learning to the reference TGI trainer."""

from __future__ import annotations

import os

from nazarite.TGI.xz1.env import MJLocoSim
from nazarite.TGI.xz1.training.config import parse_args
from nazarite.TGI.xz1.training.trainer import Trainer


class TGIOnPolicyRunner:
    """Task-registry runner; the TGI optimization loop remains authoritative."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        del kwargs
        self.env = env
        self.train_cfg = train_cfg
        self.log_dir = log_dir or os.path.join("logs", "tgi", "xz1")
        self.device = str(device)
        self.resume_path = None
        self.trainer: Trainer | None = None

    def add_git_repo_to_log(self, path: str) -> None:
        del path

    def load(self, path: str, *args, **kwargs) -> None:
        del args, kwargs
        self.resume_path = path

    def learn(
        self,
        num_learning_iterations: int,
        init_at_random_ep_len: bool = False,
    ) -> None:
        del init_at_random_ep_len
        cfg = parse_args([])
        cfg.log_dir = os.path.abspath(self.log_dir)
        cfg.iterations = int(num_learning_iterations)
        cfg.num_envs = self.env.num_envs
        cfg.seed = int(self.train_cfg.get("seed", cfg.seed))
        cfg.device = self.device
        cfg.resume = self.resume_path
        cfg.async_collect = 0
        sim = MJLocoSim(
            self.env,
            sgs_spawns=cfg.sgs_spawns,
            sgs_dirs=cfg.sgs_dirs,
            sgs_window=cfg.sgs_window,
            sgs_neighbor=cfg.sgs_neighbor,
            sgs_target=cfg.sgs_target,
        )
        self.trainer = Trainer(cfg, sim=sim)
        self.trainer.run()

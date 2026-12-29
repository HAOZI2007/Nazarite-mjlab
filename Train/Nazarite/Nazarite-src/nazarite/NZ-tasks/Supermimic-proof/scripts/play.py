# Copyright (c) 2026-2027 zh
"""
内容：
    播放 XZ2 SuperMimic 检查点，或使用零动作、随机动作查看任务环境。

用法：
    uv run --no-sync python Nazarite-src/scripts/play_xz2_supermimic_proof.py Nazarite-XZ2-SuperMimic-Proof-Rough --checkpoint-file logs/supermimic_proof/xz2_supermimic_proof/实验目录/model_100.pt
    uv run --no-sync python Nazarite-src/scripts/play_xz2_supermimic_proof.py Nazarite-XZ2-SuperMimic-Proof-Flat --agent zero --num-envs 1 --viewer viser
    uv run --no-sync python Nazarite-src/scripts/play_xz2_supermimic_proof.py Nazarite-XZ2-SuperMimic-Proof-Flat --agent zero --num-envs 1 --viewer native
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch
import tyro

import mjlab
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer

from ..xz2.rl.viewer import SuperMimicViserPlayViewer


@dataclass(frozen=True)
class PlayConfig:
    """策略、设备、录像和查看器参数。"""

    agent: Literal["zero", "random", "trained"] = "trained"
    checkpoint_file: str | None = None
    num_envs: int | None = None
    device: str | None = None
    video: bool = False
    video_length: int = 200
    video_height: int | None = None
    video_width: int | None = None
    viewer: Literal["native", "viser"] = "viser"
    no_terminations: bool = False
    """关闭所有终止条件，便于持续观察。"""


def _print_help(stream) -> None:
    """显示项目当前支持的播放任务。"""
    from ..xz2.config.train_cfg import ALL_TASKS

    print(f"usage: {sys.argv[0]} TASK [OPTIONS]", file=stream)
    print(f"Run '{sys.argv[0]} TASK --help' for playback options.", file=stream)
    print("Available tasks:", file=stream)
    for task in sorted(ALL_TASKS):
        print(f"  {task}", file=stream)


def run_viewer(env, policy, cfg: PlayConfig, device: str) -> None:
    """默认使用浏览器查看器；原生窗口由参数显式选择，结束后由调用方关闭环境。"""
    viewer = cfg.viewer
    print(f"[INFO] Playing with: device={device}, viewer={viewer}", flush=True)
    viewer_cls = {"native": NativeMujocoViewer, "viser": SuperMimicViserPlayViewer}[
        viewer
    ]
    play_viewer = viewer_cls(env, policy)
    if viewer == "viser":
        # MuJoCo 负俯仰角表示从上方看；Viser 用正角度把相机放在目标上方。
        play_viewer.cfg = replace(play_viewer.cfg, elevation=-play_viewer.cfg.elevation)
    play_viewer.run()


def _resolve_checkpoint(cfg: PlayConfig) -> Path | None:
    """解析训练策略需要的检查点；虚拟策略不读取文件。"""
    if cfg.agent != "trained":
        return None
    if not cfg.checkpoint_file:
        raise SystemExit("Playing a trained policy requires --checkpoint-file")
    checkpoint = Path(cfg.checkpoint_file).expanduser().resolve()
    print(f"[INFO] Loading checkpoint: {checkpoint}", flush=True)
    return checkpoint


def run_play(task_id: str, cfg: PlayConfig) -> None:
    """装配 SuperMimic 播放环境和策略，并确保退出时关闭环境。"""
    checkpoint = _resolve_checkpoint(cfg)
    configure_torch_backends()
    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    from ..xz2.config.train_cfg import DISTILL_TASK_ID

    if task_id == DISTILL_TASK_ID:
        from ..xz2.rl.distill_playback import make_distill_playback_env

        env, policy = make_distill_playback_env(
            checkpoint_file=checkpoint,
            agent=cfg.agent,
            num_envs=cfg.num_envs,
            device=device,
            video=cfg.video,
            video_length=cfg.video_length,
            video_height=cfg.video_height,
            video_width=cfg.video_width,
            no_terminations=cfg.no_terminations,
        )
    else:
        from ..xz2.rl.playback import make_playback_env

        env, policy = make_playback_env(
            task_id,
            checkpoint_file=checkpoint,
            agent=cfg.agent,
            num_envs=cfg.num_envs,
            device=device,
            video=cfg.video,
            video_length=cfg.video_length,
            video_height=cfg.video_height,
            video_width=cfg.video_width,
            no_terminations=cfg.no_terminations,
        )
    try:
        if cfg.no_terminations:
            print("[INFO] Terminations disabled.")
        run_viewer(env, policy, cfg, device)
    finally:
        env.close()


def main() -> None:
    """解析当前唯一支持的 SuperMimic 播放协议。"""
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        _print_help(sys.stdout)
        return
    task_id = sys.argv[1]
    from ..xz2.config.train_cfg import ALL_TASKS

    if task_id not in ALL_TASKS:
        _print_help(sys.stderr)
        raise SystemExit(f"Unknown XZ2 PROOF task: {task_id}")
    cfg = tyro.cli(
        PlayConfig,
        args=sys.argv[2:],
        prog=f"{sys.argv[0]} {task_id}",
        config=mjlab.TYRO_FLAGS,
    )
    run_play(task_id, cfg)


if __name__ == "__main__":
    main()

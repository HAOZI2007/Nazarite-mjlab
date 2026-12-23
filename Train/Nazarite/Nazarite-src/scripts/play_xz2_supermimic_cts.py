# Copyright (c) 2026-2027 zh
"""
内容：加载XZ2 CTS检查点并播放盲走学生策略。

用法：
    uv run python Nazarite-src/scripts/play_xz2_supermimic_cts.py \\
        Nazarite-XZ2-SuperMimic-CTS-Moe-Rough --checkpoint <实验目录>/model_10000.pt
"""

from __future__ import annotations

import argparse
import importlib

from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=(
            "Nazarite-XZ2-SuperMimic-CTS-Moe-Flat",
            "Nazarite-XZ2-SuperMimic-CTS-Moe-Rough",
        ),
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--viewer", choices=("native", "viser"), default="native")
    args = parser.parse_args()

    playback = importlib.import_module(
        "nazarite.NZ-tasks.SuperMimic-CTS-Moe.xz2.rl.playback"
    )
    env, policy = playback.make_playback_env(
        args.task,
        checkpoint_file=args.checkpoint,
        num_envs=1,
        device=args.device,
    )
    try:
        viewer = NativeMujocoViewer if args.viewer == "native" else ViserPlayViewer
        viewer(env, policy).run()
    finally:
        env.close()


if __name__ == "__main__":
    main()

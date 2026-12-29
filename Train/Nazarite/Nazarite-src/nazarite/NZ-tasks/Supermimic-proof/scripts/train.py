# Copyright (c) 2026-2027 zh
"""
内容：
    启动 XZ2 SuperMimic 训练，仅接受本项目保留的任务标识。

用法：
    uv run --no-sync python Nazarite-src/scripts/train_xz2_supermimic_proof.py Nazarite-XZ2-SuperMimic-Proof-Flat --device cuda:0 --num-envs 1024
"""

from __future__ import annotations

import sys


def _print_help(stream) -> None:
    """显示项目当前支持的训练任务。"""
    from ..xz2.config.train_cfg import ALL_TASKS

    print(f"usage: {sys.argv[0]} <TASK> [OPTIONS]", file=stream)
    print(f"Run '{sys.argv[0]} <TASK> --help' for task-specific options.", file=stream)
    print("Available tasks:\n  " + "\n  ".join(sorted(ALL_TASKS)), file=stream)


def main() -> None:
    """调用 SuperMimic 训练入口，任务模式由配置分发表解析。"""

    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        _print_help(sys.stdout)
        return
    task_id = sys.argv[1]
    from ..xz2.config.train_cfg import ALL_TASKS

    if task_id not in ALL_TASKS:
        _print_help(sys.stderr)
        raise SystemExit(f"Unknown XZ2 PROOF task: {task_id}")
    from ..xz2.cli import train_main

    train_main(task_id, sys.argv[2:])


if __name__ == "__main__":
    main()

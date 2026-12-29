# Copyright (c) 2026-2027 zh
"""
内容：
    从训练检查点离线导出教师（TorchScript／ONNX）或 PROOF 深度学生（双拆分与合并 ONNX）部署产物。

用法：
    uv run --no-sync python Nazarite-src/scripts/export_xz2_supermimic_proof.py logs/supermimic_proof/xz2_supermimic_proof/实验目录/model_1000.pt exports/xz2_teacher
    uv run --no-sync python Nazarite-src/scripts/export_xz2_supermimic_proof.py logs/proof_distill/xz2_parkour_rssm/实验目录/student_100000.pt exports/xz2_student
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    """读取检查点与同目录任务快照，按显式命令生成部署文件。"""
    parser = argparse.ArgumentParser(
        description="Export a SuperMimic teacher or PROOF depth student checkpoint for deployment."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--iteration", type=int)
    args = parser.parse_args()

    from ..xz2.rl.checkpoints import export_checkpoint

    paths = export_checkpoint(args.checkpoint, args.directory, iteration=args.iteration)
    for kind, path in paths.items():
        print(f"[INFO] Exported {kind}: {path}", flush=True)


if __name__ == "__main__":
    main()

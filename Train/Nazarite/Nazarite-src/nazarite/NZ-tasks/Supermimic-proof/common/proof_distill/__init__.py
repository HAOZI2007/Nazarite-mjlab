# Copyright (c) 2026-2027 zh
"""内容：导出 PROOF 深度视觉学生网络、在线 DAgger 蒸馏器与 ONNX 导出接口。"""

from .config import STUDENT_MODEL_ID, ProofDistillAlgoCfg, ProofStudentModelCfg
from .distiller import DistillRolloutStorage, ProofDistiller, teacher_targets
from .export import export_student_policy
from .models import (
    DepthCNN,
    DeterministicRSSMMemory,
    ProofEquivariantRssmStudent,
    hysteresis_gate,
)

__all__ = [
    "STUDENT_MODEL_ID",
    "DepthCNN",
    "DeterministicRSSMMemory",
    "DistillRolloutStorage",
    "ProofDistillAlgoCfg",
    "ProofDistiller",
    "ProofEquivariantRssmStudent",
    "ProofStudentModelCfg",
    "export_student_policy",
    "hysteresis_gate",
    "teacher_targets",
]

# Copyright (c) 2026-2027 zh
"""内容：声明 PROOF 深度视觉学生网络与在线 DAgger 蒸馏算法配置。"""

from __future__ import annotations

from dataclasses import dataclass

STUDENT_MODEL_ID = "xz2_proof_depth_student_v1"


@dataclass
class ProofStudentModelCfg:
    """对齐 proof-loco@2cc6875 深度视觉学生并采用路线 S1（2B 镜像）+ M1（修正版 RSSM）。"""

    # 深度输入：两帧 10 Hz 裁剪后图像 (2, 23, 44)
    image_channels: int = 2
    image_height: int = 23
    image_width: int = 44
    # 深度 CNN + 投影层
    cnn_channels: tuple[int, ...] = (4, 1)
    cnn_kernel_sizes: tuple[int, ...] = (3, 3)
    cnn_strides: tuple[int, ...] = (1, 1)
    cnn_proj_hidden: tuple[int, ...] = (128,)
    cnn_proj_out: int = 64
    # 修正版确定性 RSSM 记忆（输出维度对齐教师 height_latent_dim=32）
    rssm_deter_dim: int = 128
    rssm_stoch_dim: int = 32
    # 异方差方差头与迟滞门控头
    log_var_hidden: tuple[int, ...] = (64, 64)
    log_var_clip: tuple[float, float] = (-8.0, 5.0)
    gate_hidden: tuple[int, ...] = (64, 64)
    gate_thresholds: tuple[float, float] = (0.5, 0.8)
    # 权重继承与冻结策略
    frozen_prop_encoder: bool = True
    initialize_from_teacher: bool = True


@dataclass
class ProofDistillAlgoCfg:
    """对齐 proof-loco@2cc6875 ProofGateDistillation 的在线 DAgger 超参数。"""

    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    gradient_length: int = 24  # 须整除 num_steps_per_env
    learning_rate: float = 1.0e-4
    max_grad_norm: float = 1.0
    use_muon: bool = True
    muon_adamw_weight_decay: float = 0.01
    behavior_loss_coef: float = 2.0
    latent_loss_coef: float = 2.0
    nll_loss_coef: float = 1.0
    gate_loss_coef: float = 1.0
    latent_warmup_iterations: int = 500
    use_bf16: bool = True
    storage_depth_fp16: bool = True
    compile_distill: bool = True
    compile_backend: str = "inductor"

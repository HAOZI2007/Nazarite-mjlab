# Copyright (c) 2026-2027 zh
"""内容：声明 XZ2 PROOF 深度视觉学生蒸馏配置（S1 2B 镜像 + M1 修正版 RSSM + D435i 参数）。

参考来源：
    - proof-loco@2cc6875: vanilla_vision_parkour_env_cfg.py, events_cfg.py,
      z_rl_proof_distillation_cfg.py
"""

from __future__ import annotations

from dataclasses import dataclass

from ...common.proof_distill.config import ProofDistillAlgoCfg, ProofStudentModelCfg
from .xz2_reference_supermimic_config import XZ2ReferenceCfg


class XZ2ProofDistillCfg(XZ2ReferenceCfg):
    """复用现有 Parkour 地形资产与物理/DR/课程配方，追加 D435i 深度相机与蒸馏超参。"""

    algorithm = "proof_distill_rssm"

    def __init__(self):
        super().__init__(terrain_mode="parkour")

    class depth_camera:
        """仿真暂用上游 D435i 外参，真机使用前按 XZ2 安装位姿标定。"""

        pos = (0.334, 0.017, 0.089)  # 相对 robot/base_link 的 D435i 深度光心位置（米）
        pitch_deg = 30.0  # 向下俯仰角（度）
        width = 48
        height = 27
        hfov_deg = 87.0
        vfov_deg = 58.0
        max_distance = 2.0
        update_period = 0.05  # 20 Hz
        history_length = 4  # 2 输出帧、跳 2 帧、最大延迟 1 帧：(2-1)*2+1+1=4
        history_skip_frames = 2  # 每隔 1 帧取样 -> 10 Hz 帧间隔
        num_output_frames = 2
        delay_range = (0, 1)  # 0~0.05 s 均匀延迟
        # 启动时逐环境固定的安装外参扰动（proof-loco@2cc6875 VisionEventCfg）
        extrinsic_pos_range = (-0.008, 0.008)
        extrinsic_roll_yaw_deg = (-2.0, 2.0)
        extrinsic_pitch_deg = (-6.0, 6.0)

    class depth_noise:
        """1~5 级深度预处理与真实传感器噪声（不触发 OOD invalid_mask）。"""

        crop = (2, 2, 2, 2)  # 上下左右各裁 2 px -> 23x44
        blur_kernel = 3
        blur_sigma = 1.0
        sparse_artifact_prob = 1.0e-4
        sparse_artifact_size = (2.0, 0.5)
        sparse_artifact_values = (0.0, 1.0)
        depth_range = (0.1, 2.0)
        # 模拟 D435i 双目基线侧边盲带，不触发关门。
        side_mask_sides = ("left", "right")
        side_mask_width = (0, 8)
        side_mask_start_prob = 0.02
        side_mask_duration = (2, 10)
        side_mask_values = (0.0, 1.0)

    class depth_corruption:
        """第 6 级 OOD 深度破坏（仅在非跑酷地形启用，同步置 teacher mask / gate 目标为 0）。"""

        enabled = True
        start_prob = 0.01
        duration_range = (2, 100)  # 20 Hz 下 0.1~5.0 s
        full_frame_prob = 0.5
        strong_noise_prob = 0.3
        strong_artifact_prob = 0.2
        stripe_prob = 0.0  # 未见评估模式，训练默认关闭
        sparkle_prob = 0.0  # 未见评估模式，训练默认关闭
        full_frame_values = (0.0, 1.0)
        strong_noise_std = (0.15, 0.45)
        strong_artifact_prob_px = 0.01
        strong_artifact_max_blocks = 3
        strong_artifact_size = (8.0, 2.0)
        strong_artifact_values = (0.0, 1.0)

    @dataclass
    class student(ProofStudentModelCfg):
        """S1（2B 镜像）+ M1（修正版 RSSM）学生网络超参。"""

    @dataclass
    class distill(ProofDistillAlgoCfg):
        """在线 DAgger 蒸馏训练与保存超参。"""

        max_iterations: int = XZ2ReferenceCfg.runner.max_iterations
        save_interval: int = XZ2ReferenceCfg.runner.save_interval
        log_interval: int = 10

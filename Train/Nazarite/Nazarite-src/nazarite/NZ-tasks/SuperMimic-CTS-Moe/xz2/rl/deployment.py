# Copyright (c) 2026-2027 zh
"""
内容：
    由检查点装配部署策略，并生成与任务配置一致的部署语义元数据。
"""

from __future__ import annotations

from pathlib import Path

import torch

from ...common.supermimic.config import SuperMimicConfig
from ...common.supermimic.export import export_policy
from ...common.supermimic.interfaces import AlgorithmSpec
from ...common.supermimic.policy import MoeActor
from ..config.loading import apply_settings, read_settings
from ..config.xz2_supermimic_config import XZ2SuperMimicCfg
from ..mdp.state_spec import JOINT_NAMES


def deployment_metadata(cfg, *, algorithm, actor) -> dict:
    """网络输入布局取实际策略，物理动作与任务参数取配置快照。"""
    control = cfg.control
    width = actor.observation_dim
    phase_enabled = width == 47
    phase_layout = [{"name": "gait_phase_sin_cos", "width": 2}] if phase_enabled else []
    command_frame = f"{cfg.reward.tracking_linear_frame}_xy_world_yaw"
    return {
        "algorithm": "supermimic_cts_moe_student",
        "inference_action": "deterministic_mean",
        "input_shape": [None, width * actor.history_length],
        "observation_dim": width, "history_length": actor.history_length,
        "observation_layout": [
            {"name": "base_angular_velocity_body", "width": 3},
            {"name": "projected_gravity_body", "width": 3},
            {"name": f"velocity_command_{command_frame}", "width": 3},
            {"name": "joint_position_offset_with_encoder_bias", "width": 12},
            {"name": "joint_velocity", "width": 12},
            {"name": "previous_unscaled_action", "width": 12},
        ] + phase_layout,
        "joint_names": list(JOINT_NAMES), "action_joint_names": list(JOINT_NAMES),
        "default_joint_positions": [float(cfg.init_state.default_joint[name]) for name in JOINT_NAMES],
        "stance_precompensation": [
            float(cfg.stance.precompensation[name]) for name in JOINT_NAMES
        ],
        "action_scales": [
            control.action_scales[name]
            for _ in range(4)
            for name in ("hip", "thigh", "shank")
        ],
        "joint_target_formula": (
            "default_joint_positions + stance_precompensation + "
            "actions * action_scales"
        ),
        "joint_target_coordinate": "encoder",
        "simulation_physical_target_formula": (
            "default_joint_positions + stance_precompensation + "
            "actions * action_scales"
        ),
        "control_dt_seconds": float(cfg.sim.timestep * cfg.control.decimation),
        "command_frame": command_frame,
        "observation_semantics": ("blind_proprioception_and_heading_velocity_command" if cfg.reward.tracking_linear_frame == "heading"
                                  else "blind_proprioception_and_body_xy_world_yaw_command"),
        "history_encoder": {"type": "mixture_of_experts", "input": "blind_observation_history",
                            "latent_dim": int(algorithm.moe_latent_dim),
                            "velocity_dim": 3, "encoded_dim": int(algorithm.moe_latent_dim) + 3,
                            "latent_normalization": "l2_after_mixture", "velocity_normalization": "none",
                            "experts": int(algorithm.moe_expert_num),
                            "gate": "softmax_over_experts",
                            "current_frame_fused_with_latent": True},
        "actor_input_dim": int(algorithm.moe_latent_dim) + 3 + width,
        "actor_input_order": "latent_body_velocity_current_frame",
        "velocity_input": "estimated_current_body_linear_velocity",
        "velocity_estimation": {"dimension": 3, "frame": "body", "time": "current", "units": "m/s",
                                "components": ["vx", "vy", "vz"], "supervision": "same_time_real_state_mse"},
        "gait_phase": {
            "observed": phase_enabled, "columns": [45, 46] if phase_enabled else [],
            "clock": "episode_elapsed_time",
            "period_seconds": cfg.reward.gait.period if phase_enabled else None,
            "phase_formula": "(round(episode_elapsed_time / control_dt) % (period / control_dt)) / (period / control_dt)",
            "feature_order": ["sin(2*pi*phase)", "cos(2*pi*phase)"],
            "command_magnitude_formula": "l2(command[:2]) + abs(command[2])",
            "moving_condition": "command_magnitude > standing_command_threshold",
            "standing_command_threshold": (
                cfg.reward.gait.command_threshold if phase_enabled else None
            ),
            "standing_features": "zero",
        },
        "reference_commit": "d9eee9b3f248e5300e636c433255db2c1c3e086a",
    }


def checkpoint_actor(checkpoint: dict):
    """只从检查点装配actor；部署不分任务策略之外的世界模型与critic。"""
    spec = AlgorithmSpec(**checkpoint["spec"])
    if checkpoint.get("format") != "supermimic_cts_moe_velocity_v1":
        raise ValueError("Expected a CTS checkpoint")
    algorithm = SuperMimicConfig(**checkpoint["config"])
    actor = MoeActor(spec, algorithm)
    teacher_prefixes = ("teacher_encoder.", "teacher_normalizer.")
    student = {key: value for key, value in checkpoint["actor"].items()
               if not key.startswith(teacher_prefixes)}
    actor.load_state_dict(student, strict=True)
    return actor.eval().requires_grad_(False), algorithm


def export_checkpoint(checkpoint_path: str | Path, directory: str | Path, *, iteration: int | None = None):
    """读取检查点与同目录任务快照，导出PT/ONNX/JSON三件套。"""
    path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings, _ = read_settings(path.parent / "task_config.json")
    cfg = XZ2SuperMimicCfg()
    apply_settings(cfg, settings, replace_mappings=True)
    actor, algorithm = checkpoint_actor(checkpoint)
    iteration = checkpoint["iteration"] if iteration is None else iteration
    metadata = deployment_metadata(cfg, algorithm=algorithm, actor=actor)
    # 离线重建的 actor 使用 FP32；训练来源精度由检查点执行配置保留。
    metadata["source_network_precision"] = "bf16" if checkpoint["execution"]["actor_bf16"] else "fp32"
    return export_policy(actor, Path(directory).expanduser().resolve(), iteration=iteration,
                         metadata=metadata)

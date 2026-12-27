# Copyright (c) 2026-2027 zh
"""
内容：
    由检查点装配部署策略，并生成与任务配置一致的部署语义元数据。
"""

from __future__ import annotations

from pathlib import Path

import torch

from nazarite.config.robot_config.xz2_cfg import xz2_joint_target_limits

from ...common.supermimic.config import SuperMimicConfig
from ...common.supermimic.export import export_policy
from ...common.supermimic.interfaces import AlgorithmSpec
from ...common.supermimic.policy import make_actor
from ..config.loading import load_inference_config
from ..mdp.state_spec import JOINT_NAMES


def deployment_metadata(cfg, *, algorithm, actor) -> dict:
    """网络输入布局取实际策略，物理动作与任务参数取配置快照。"""
    control = cfg.control
    limits = xz2_joint_target_limits()
    width = actor.observation_dim
    phase_enabled = width == 47
    command_frame = f"{cfg.reward.tracking_linear_frame}_xy_world_yaw"
    layout = [
        {"name": "base_angular_velocity_body", "width": 3},
        {"name": "projected_gravity_body", "width": 3},
        {"name": "joint_position_offset_with_encoder_bias", "width": 12},
        {"name": "joint_velocity", "width": 12},
        {"name": "previous_unscaled_action", "width": 12},
        {"name": f"velocity_command_{command_frame}", "width": 3},
    ]
    if phase_enabled:
        layout.append({"name": "gait_phase_sin_cos", "width": 2})
    return {
        "algorithm": "moe_history_encoder",
        "inference_action": "deterministic_mean",
        "input_shape": [None, width * actor.history_length],
        "observation_dim": width, "history_length": actor.history_length,
        "observation_layout": layout,
        "joint_names": list(JOINT_NAMES), "action_joint_names": list(JOINT_NAMES),
        "default_joint_positions": [float(cfg.init_state.default_joint[name]) for name in JOINT_NAMES],
        "action_scales": [
            control.action_scales[name]
            for _ in range(4)
            for name in ("hip", "thigh", "shank")
        ],
        "joint_target_lower": [limits[name][0] for name in JOINT_NAMES],
        "joint_target_upper": [limits[name][1] for name in JOINT_NAMES],
        "joint_target_formula": (
            "clip(default_joint_positions + actions * action_scales, "
            "joint_target_lower, joint_target_upper)"
        ),
        "joint_target_coordinate": "encoder",
        "simulation_physical_target_formula": (
            "clip(default_joint_positions + actions * action_scales, "
            "joint_target_lower, joint_target_upper) - encoder_bias"
        ),
        "joint_velocity_limit_rad_s": control.velocity_limit,
        "joint_stiffness": [control.stiffness[name.split("_")[1]] for name in JOINT_NAMES],
        "joint_damping": [control.damping[name.split("_")[1]] for name in JOINT_NAMES],
        "joint_armature": [control.armature[name.split("_")[1]] for name in JOINT_NAMES],
        "joint_effort_limit": [control.effort_limit[name.split("_")[1]] for name in JOINT_NAMES],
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
            "mask_entire_history": getattr(actor, "standing_phase_threshold", None) is not None,
        },
        "reference_commit": "d9eee9b3f248e5300e636c433255db2c1c3e086a",
    }


def checkpoint_actor(checkpoint: dict):
    """只从检查点装配actor；部署不分任务策略之外的世界模型与critic。"""
    spec = AlgorithmSpec(**checkpoint["spec"])
    algorithm = SuperMimicConfig(**checkpoint["config"])
    actor = make_actor(spec, algorithm)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    return actor.eval().requires_grad_(False), algorithm


def export_checkpoint(checkpoint_path: str | Path, directory: str | Path, *, iteration: int | None = None):
    """读取检查点与同目录任务快照，导出PT/ONNX/JSON三件套。"""
    path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = load_inference_config(path.parent / "task_config.json")
    actor, algorithm = checkpoint_actor(checkpoint)
    iteration = int(checkpoint["iteration"]) if iteration is None else iteration
    metadata = deployment_metadata(cfg, algorithm=algorithm, actor=actor)
    # 离线重建的 actor 使用 FP32；训练来源精度由检查点执行配置保留。
    metadata["source_network_precision"] = "bf16" if checkpoint["execution"]["actor_bf16"] else "fp32"
    return export_policy(actor, Path(directory).expanduser().resolve(), iteration=iteration,
                         metadata=metadata)

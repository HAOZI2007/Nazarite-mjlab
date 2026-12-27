"""Inference helpers for the XZ2 SuperMimic-MoE history policy."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort

LEGACY_FRAME_DIM = 45
FRAME_DIM = 47
HISTORY_LENGTH = 5
OBS_DIM = FRAME_DIM * HISTORY_LENGTH
ACTION_DIM = 12
LEGACY_LAYOUT = [
    "base_angular_velocity_body",
    "projected_gravity_body",
    "velocity_command_body_xy_world_yaw",
    "joint_position_offset_with_encoder_bias",
    "joint_velocity",
    "previous_unscaled_action",
]
OBSERVATION_LAYOUT_NAMES = [
    "base_angular_velocity_body",
    "projected_gravity_body",
    "joint_position_offset_with_encoder_bias",
    "joint_velocity",
    "previous_unscaled_action",
    "velocity_command_body_xy_world_yaw",
    "gait_phase_sin_cos",
]


class SuperMimicMoEPolicy:
    """Keep the oldest-first five-frame input expected by the trained actor."""

    def __init__(self, path: str | Path, *, joint_names: list[str]) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Policy not found: {self.path}")
        self.session = ort.InferenceSession(
            str(self.path), providers=["CPUExecutionProvider"]
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("SuperMimic policy must have one input and one output")
        width = inputs[0].shape[-1]
        if (
            width not in (OBS_DIM, LEGACY_FRAME_DIM * HISTORY_LENGTH)
            or outputs[0].shape[-1] != ACTION_DIM
        ):
            raise ValueError(
                f"Expected 225 or {OBS_DIM} inputs and {ACTION_DIM} actions, got "
                f"{inputs[0].shape}-to-{outputs[0].shape}"
            )
        self.frame_dim = width // HISTORY_LENGTH
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        if "stance_precompensation" in metadata or "joint_target_lower" not in metadata:
            warnings.warn(
                "This model predates default-angle targets or lacks target limits. "
                "Use a newly trained model for validation.",
                stacklevel=2,
            )
        if (
            json.loads(metadata.get("history_order", '""'))
            != "frame_major_oldest_first"
        ):
            raise ValueError("SuperMimic policy must use oldest-first frame history")
        exported_layout = metadata.get("observation_layout")
        if exported_layout is not None:
            layout_names = [item["name"] for item in json.loads(exported_layout)]
            expected = (
                OBSERVATION_LAYOUT_NAMES
                if self.frame_dim == FRAME_DIM
                else LEGACY_LAYOUT
            )
            if layout_names != expected:
                raise ValueError(
                    "SuperMimic policy observation order does not match XZ2"
                )
        exported_joints = metadata.get("joint_names")
        if exported_joints is not None and json.loads(exported_joints) != joint_names:
            raise ValueError("SuperMimic policy joint order does not match XZ2")
        # Older exports without scale metadata used 0.25 for all twelve joints.
        self.action_scales = np.asarray(
            json.loads(metadata["action_scales"])
            if "action_scales" in metadata
            else [0.25] * ACTION_DIM,
            dtype=np.float32,
        )
        if (
            self.action_scales.shape != (ACTION_DIM,)
            or not np.isfinite(self.action_scales).all()
            or (self.action_scales <= 0).any()
        ):
            raise ValueError("Expected 12 finite positive XZ2 action scales")
        self.velocity_limit = json.loads(
            metadata.get("joint_velocity_limit_rad_s", "null")
        )
        if self.velocity_limit is not None and (
            not np.isfinite(self.velocity_limit) or self.velocity_limit <= 0
        ):
            raise ValueError("Expected a finite positive joint velocity limit")
        self.joint_gains = None
        if "joint_stiffness" in metadata or "joint_damping" in metadata:
            gains = np.asarray(
                [
                    json.loads(metadata[key])
                    for key in ("joint_stiffness", "joint_damping")
                ],
                dtype=np.float64,
            )
            if (
                gains.shape != (2, ACTION_DIM)
                or not np.isfinite(gains).all()
                or (gains < 0).any()
            ):
                raise ValueError(
                    "Expected 12 finite non-negative stiffness and damping gains"
                )
            self.joint_gains = gains
        # Older ONNX files rely on the XZ2 model for inertia and torque limits.
        self.actuator_limits = None
        if "joint_armature" in metadata or "joint_effort_limit" in metadata:
            if self.joint_gains is None or "action_scales" not in metadata:
                raise ValueError("Incomplete XZ2 actuator metadata")
            armature, effort = (
                np.asarray(json.loads(metadata.get(key, "null")), dtype=np.float64)
                for key in ("joint_armature", "joint_effort_limit")
            )
            if (
                armature.shape != (ACTION_DIM,)
                or effort.shape != (ACTION_DIM,)
                or not np.isfinite(armature).all()
                or not np.isfinite(effort).all()
                or (armature < 0).any()
                or (effort <= 0).any()
            ):
                raise ValueError("Invalid XZ2 joint armature or effort limit")
            self.actuator_limits = armature, effort
        phase = json.loads(metadata.get("gait_phase", "{}"))
        self.period = (
            float(phase.get("period_seconds", 0.6))
            if self.frame_dim == FRAME_DIM
            else None
        )
        self.threshold = (
            float(phase.get("standing_command_threshold", 0.1))
            if self.frame_dim == FRAME_DIM
            else 0.1
        )
        if self.period is not None and (
            not np.isfinite(self.period) or self.period <= 0
        ):
            raise ValueError("Invalid gait period")
        self.episode_step = 0
        self.history: np.ndarray | None = None
        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)

    def reset(self) -> None:
        self.episode_step = 0
        self.history = None
        self.last_action.fill(0.0)

    def step(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (self.frame_dim,) or not np.isfinite(frame).all():
            raise ValueError(f"SuperMimic frame must be finite and {(self.frame_dim,)}")
        if self.history is None:
            self.history = np.repeat(frame[None, :], HISTORY_LENGTH, axis=0)
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        result = self.session.run(
            [self.output_name],
            {self.input_name: self.history.reshape(1, -1)},
        )
        action = np.asarray(result[0], dtype=np.float32)[0]
        if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
            raise FloatingPointError("SuperMimic-MoE policy returned an invalid action")
        self.episode_step += 1
        self.last_action = action.copy()
        return self.last_action

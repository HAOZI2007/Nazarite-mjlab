"""Inference helpers for the XZ2 SuperMimic-MoE history policy."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort

FRAME_DIM = 45
HISTORY_LENGTH = 5
OBS_DIM = FRAME_DIM * HISTORY_LENGTH
ACTION_DIM = 12
OBSERVATION_LAYOUT_NAMES = [
    "base_angular_velocity_body",
    "projected_gravity_body",
    "velocity_command_body_xy_world_yaw",
    "joint_position_offset_with_encoder_bias",
    "joint_velocity",
    "previous_unscaled_action",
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
        if inputs[0].shape[-1] != OBS_DIM or outputs[0].shape[-1] != ACTION_DIM:
            raise ValueError(
                f"Expected {OBS_DIM}-to-{ACTION_DIM} ONNX contract, got "
                f"{inputs[0].shape}-to-{outputs[0].shape}"
            )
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
            if layout_names != OBSERVATION_LAYOUT_NAMES:
                raise ValueError(
                    "SuperMimic policy observation order does not match XZ2"
                )
        exported_joints = metadata.get("joint_names")
        if exported_joints is not None and json.loads(exported_joints) != joint_names:
            raise ValueError("SuperMimic policy joint order does not match XZ2")
        self.history: np.ndarray | None = None
        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)

    def reset(self) -> None:
        self.history = None
        self.last_action.fill(0.0)

    def step(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (FRAME_DIM,) or not np.isfinite(frame).all():
            raise ValueError(f"SuperMimic frame must be finite and {(FRAME_DIM,)}")
        if self.history is None:
            self.history = np.repeat(frame[None, :], HISTORY_LENGTH, axis=0)
        else:
            self.history[:-1] = self.history[1:].copy()
            self.history[-1] = frame
        result = self.session.run(
            [self.output_name],
            {self.input_name: self.history.reshape(1, OBS_DIM)},
        )
        action = np.asarray(result[0][0], dtype=np.float32)
        if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
            raise FloatingPointError("SuperMimic-MoE policy returned an invalid action")
        self.last_action = action.copy()
        return self.last_action

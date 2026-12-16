"""Fit-result exports and XZ2 mjlab training-config integration."""

import json
from pathlib import Path

import numpy as np

from Real2Sim.config import (
    HIP_THIGH_KD,
    HIP_THIGH_KP,
    JOINT_NAMES,
    NUM_JOINTS,
    PARAMETER_NAMES,
    SHANK_KD,
    SHANK_KP,
    SIM_TIMESTEP,
    parameter_bounds,
)


def load_fit(path: str | Path) -> dict[str, float | np.ndarray]:
    """Load a named fit artifact and reject a changed joint/parameter order."""
    with np.load(path) as result:
        names = tuple(str(name) for name in result["names"])
        values = np.asarray(result["values"], dtype=np.float64)
        timestep = (
            float(result["timestep_s"]) if "timestep_s" in result else SIM_TIMESTEP
        )
    if names != PARAMETER_NAMES or values.shape != (len(PARAMETER_NAMES),):
        raise ValueError("Fit artifact parameter names or shape do not match XZ2")
    if not np.all(np.isfinite(values)):
        raise ValueError("Fit artifact contains non-finite parameter values")
    if not np.isfinite(timestep) or timestep <= 0:
        raise ValueError("Fit artifact timestep must be finite and positive")
    lower, upper = parameter_bounds(timestep=timestep)
    if np.any(values < lower) or np.any(values > upper):
        raise ValueError("Fit artifact contains parameters outside the XZ2 bounds")
    return {
        "armature": values[:NUM_JOINTS],
        "viscous_damping": values[NUM_JOINTS : 2 * NUM_JOINTS],
        "frictionloss": values[2 * NUM_JOINTS : 3 * NUM_JOINTS],
        "encoder_bias": values[3 * NUM_JOINTS : 4 * NUM_JOINTS],
        "timestep_s": timestep,
        "delay_steps": int(np.rint(values[-1])),
        "delay_ms": float(np.rint(values[-1]) * timestep * 1000),
        "values": values,
    }


def _relative_ranges(
    values: np.ndarray, relative_spread: float, absolute_floor: float
) -> dict[str, tuple[float, float]]:
    ranges = {}
    for name, value in zip(JOINT_NAMES, values, strict=True):
        width = max(abs(float(value)) * relative_spread, absolute_floor)
        ranges[name] = (max(0.0, float(value) - width), float(value) + width)
    return ranges


def export_parameter_bundle(
    parameter_path: str | Path,
    output_dir: str | Path,
    relative_spread: float = 0.1,
    encoder_bias_spread: float = 0.005,
) -> tuple[Path, Path]:
    """Write simulator-training values and a separate runtime review file."""
    if relative_spread < 0 or encoder_bias_spread < 0:
        raise ValueError("Parameter spreads must be non-negative")
    fitted = load_fit(parameter_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sim_parameters = {
        name: {
            joint: float(value)
            for joint, value in zip(JOINT_NAMES, fitted[name], strict=True)
        }
        for name in ("armature", "viscous_damping", "frictionloss", "encoder_bias")
    }
    training = {
        "robot": "XZ2",
        "joint_order": list(JOINT_NAMES),
        "identified_center": sim_parameters,
        "randomization_ranges": {
            "armature": _relative_ranges(fitted["armature"], relative_spread, 1e-5),
            "viscous_damping": _relative_ranges(
                fitted["viscous_damping"], relative_spread, 1e-4
            ),
            "frictionloss": _relative_ranges(
                fitted["frictionloss"], relative_spread, 1e-4
            ),
            "encoder_bias": {
                joint: (
                    float(value) - encoder_bias_spread,
                    float(value) + encoder_bias_spread,
                )
                for joint, value in zip(
                    JOINT_NAMES, fitted["encoder_bias"], strict=True
                )
            },
        },
        "command_delay_steps": fitted["delay_steps"],
        "command_delay_ms": fitted["delay_ms"],
        "identification_timestep_s": fitted["timestep_s"],
        "pd_gains": {
            "kp": [HIP_THIGH_KP if i % 3 != 2 else SHANK_KP for i in range(NUM_JOINTS)],
            "kd": [HIP_THIGH_KD if i % 3 != 2 else SHANK_KD for i in range(NUM_JOINTS)],
        },
    }
    runtime = {
        "robot": "XZ2",
        "encoder_bias_rad": sim_parameters["encoder_bias"],
        "command_delay_steps": fitted["delay_steps"],
        "command_delay_ms": fitted["delay_ms"],
        "requires_review_before_hardware_use": True,
        "note": (
            "Compare encoder_bias_rad with the motor calibration file and verify "
            "its sign before applying. Keep it separate from the policy stance "
            "compensation in stand.target. Armature, damping, and frictionloss "
            "describe simulator dynamics and are not runtime motor commands."
        ),
    }
    training_path = output_dir / "xz2_training_parameters.json"
    runtime_path = output_dir / "xz2_runtime_review.json"
    training_path.write_text(
        json.dumps(training, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    runtime_path.write_text(
        json.dumps(runtime, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return training_path, runtime_path


def _identified_encoder_bias(
    env,
    env_ids,
    bias_ranges: dict[str, tuple[float, float]],
    asset_cfg,
) -> None:
    """Sample per-joint encoder biases around the identified XZ2 values."""
    import torch

    asset = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
        joint_ids = torch.arange(asset.num_joints, device=env.device)
    else:
        joint_ids = torch.as_tensor(joint_ids, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    ranges = torch.as_tensor(
        [bias_ranges[JOINT_NAMES[index]] for index in range(NUM_JOINTS)],
        device=env.device,
        dtype=torch.float32,
    )
    sample = ranges[:, 0] + torch.rand(
        (len(env_ids), NUM_JOINTS), device=env.device
    ) * (ranges[:, 1] - ranges[:, 0])
    asset.data.encoder_bias[env_ids[:, None], joint_ids[None, :]] = sample


def apply_fit_to_xz2_training_cfg(
    env_cfg,
    parameter_path: str | Path,
    relative_spread: float = 0.1,
    encoder_bias_spread: float = 0.005,
):
    """Center XZ2 training randomization on identified parameters.

    Call this after constructing ``Nazarite_HIM_Complex_Terrain_XZ2()`` and
    before creating ``ManagerBasedRlEnv``. It preserves the robot's existing PD
    gains and updates actuator command delay separately from stance targets.
    """
    from mjlab.envs.mdp import dr
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    fitted = load_fit(parameter_path)
    event_cfg = EventTermCfg
    asset_cfg = SceneEntityCfg("robot", joint_names=JOINT_NAMES)
    env_cfg.events["real2sim_armature"] = event_cfg(
        func=dr.joint_armature,
        mode="startup",
        params={
            "asset_cfg": asset_cfg,
            "ranges": _relative_ranges(fitted["armature"], relative_spread, 1e-5),
            "operation": "abs",
        },
    )
    env_cfg.events["real2sim_viscous_damping"] = event_cfg(
        func=dr.joint_damping,
        mode="startup",
        params={
            "asset_cfg": asset_cfg,
            "ranges": _relative_ranges(
                fitted["viscous_damping"], relative_spread, 1e-4
            ),
            "operation": "abs",
        },
    )
    env_cfg.events["real2sim_frictionloss"] = event_cfg(
        func=dr.joint_friction,
        mode="startup",
        params={
            "asset_cfg": asset_cfg,
            "ranges": _relative_ranges(fitted["frictionloss"], relative_spread, 1e-4),
            "operation": "abs",
        },
    )
    # PACE uses q - bias / target + bias, while mjlab uses
    # q + encoder_bias / target - encoder_bias. Convert the fitted center into
    # mjlab's sign convention before building its randomization interval.
    bias_ranges = {
        joint: (
            -float(value) - encoder_bias_spread,
            -float(value) + encoder_bias_spread,
        )
        for joint, value in zip(JOINT_NAMES, fitted["encoder_bias"], strict=True)
    }
    env_cfg.events["encoder_bias"] = event_cfg(
        func=_identified_encoder_bias,
        mode="startup",
        params={"asset_cfg": asset_cfg, "bias_ranges": bias_ranges},
    )

    robot_cfg = env_cfg.scene.entities["robot"]
    for actuator in robot_cfg.articulation.actuators:
        sim_steps = int(np.rint(fitted["delay_ms"] / (SIM_TIMESTEP * 1000)))
        actuator.delay_min_lag = sim_steps
        actuator.delay_max_lag = sim_steps
    return env_cfg

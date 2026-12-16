"""Load identified XZ2 dynamics into the HIM training environment."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from nazarite.config.robot_config.xz2_cfg import XZ2_XML

JOINT_NAMES = tuple(
    f"{leg}_{part}_joint"
    for leg in ("FL", "FR", "RR", "RL")
    for part in ("hip", "thigh", "shank")
)
DEFAULT_PARAMETER_FILE = (
    XZ2_XML.parents[6]
    / "logs/real2sim/xz2_chirp_006_bounded/xz2_training_parameters.json"
)


def _encoder_bias(
    env,
    env_ids: torch.Tensor | None,
    bias_ranges: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
) -> None:
    asset = env.scene[asset_cfg.name]
    if isinstance(asset_cfg.joint_ids, slice):
        joint_ids = torch.arange(asset.num_joints, device=env.device)
    else:
        joint_ids = torch.as_tensor(asset_cfg.joint_ids, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ranges = torch.tensor(
        [bias_ranges[name] for name in JOINT_NAMES],
        dtype=torch.float32,
        device=env.device,
    )
    samples = ranges[:, 0] + torch.rand(
        (len(env_ids), len(JOINT_NAMES)), device=env.device
    ) * (ranges[:, 1] - ranges[:, 0])
    asset.data.encoder_bias[env_ids[:, None], joint_ids[None, :]] = samples


def apply_identified_xz2_parameters(env_cfg, *, randomize: bool = True) -> Path:
    """Apply fitted XZ2 parameters, optionally sampling their training ranges."""
    parameter_file = Path(
        os.environ.get("XZ2_REAL2SIM_PARAMETERS", str(DEFAULT_PARAMETER_FILE))
    ).expanduser()
    if not parameter_file.is_file():
        raise FileNotFoundError(
            f"XZ2 fit bundle not found: {parameter_file}. Set "
            "XZ2_REAL2SIM_PARAMETERS to xz2_training_parameters.json."
        )

    bundle = json.loads(parameter_file.read_text(encoding="utf-8"))
    if (
        bundle.get("robot") != "XZ2"
        or tuple(bundle.get("joint_order", ())) != JOINT_NAMES
    ):
        raise ValueError(
            f"Fit bundle has an unexpected XZ2 joint order: {parameter_file}"
        )

    centers = bundle["identified_center"]
    ranges = bundle["randomization_ranges"]
    # _encoder_bias builds its samples in JOINT_NAMES order, so require the
    # resolved joint indices to preserve that same order.
    asset_cfg = SceneEntityCfg(
        "robot", joint_names=JOINT_NAMES, preserve_order=True
    )

    def parameter_ranges(parameter: str) -> dict[str, tuple[float, float]]:
        center = centers[parameter]
        bounds = ranges[parameter]
        if set(center) != set(JOINT_NAMES) or set(bounds) != set(JOINT_NAMES):
            raise ValueError(f"Fit bundle has incomplete {parameter} values")
        if randomize:
            return {name: tuple(bounds[name]) for name in JOINT_NAMES}
        return {
            name: (float(center[name]), float(center[name])) for name in JOINT_NAMES
        }

    for parameter, function in (
        ("armature", dr.joint_armature),
        ("viscous_damping", dr.joint_damping),
        ("frictionloss", dr.joint_friction),
    ):
        env_cfg.events[f"real2sim_{parameter}"] = EventTermCfg(
            func=function,
            mode="startup",
            params={
                "asset_cfg": asset_cfg,
                "ranges": parameter_ranges(parameter),
                "operation": "abs",
            },
        )

    bias_values = centers["encoder_bias"]
    if set(bias_values) != set(JOINT_NAMES):
        raise ValueError("Fit bundle has incomplete encoder bias values")
    # PACE uses q - bias / target + bias, while mjlab uses
    # q + encoder_bias / target - encoder_bias. Convert the center and bounds
    # when transferring the fitted value into HIM's convention.
    if set(ranges["encoder_bias"]) != set(JOINT_NAMES):
        raise ValueError("Fit bundle has incomplete encoder bias ranges")
    bias_spread = {}
    for name in JOINT_NAMES:
        if randomize:
            lower, upper = ranges["encoder_bias"][name]
            bias_spread[name] = (-float(upper), -float(lower))
        else:
            bias_spread[name] = (-float(bias_values[name]), -float(bias_values[name]))
    env_cfg.events["encoder_bias"] = EventTermCfg(
        func=_encoder_bias,
        mode="startup",
        params={"asset_cfg": asset_cfg, "bias_ranges": bias_spread},
    )

    sim_dt = float(env_cfg.sim.mujoco.timestep)
    delay_ms = float(bundle["command_delay_ms"])
    delay_center = round(delay_ms / (sim_dt * 1000.0))
    if abs(delay_center * sim_dt * 1000.0 - delay_ms) > 1e-6:
        raise ValueError(
            f"Fitted delay {delay_ms:g} ms is not an integer multiple of "
            f"the XZ2 physics step ({sim_dt * 1000:g} ms)."
        )
    delay_spread = 1 if randomize else 0
    for actuator in env_cfg.scene.entities["robot"].articulation.actuators:
        actuator.delay_min_lag = max(0, delay_center - delay_spread)
        actuator.delay_max_lag = delay_center + delay_spread

    print(
        f"[XZ2 HIM] centered actuator randomization on {parameter_file}; "
        f"command delay={delay_center} +/- {delay_spread} physics step(s)."
    )
    return parameter_file

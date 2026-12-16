"""XZ1 environment configuration for the TGI imagination trainer."""

from __future__ import annotations

from dataclasses import replace

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from nazarite.config.robot_config.xz1_cfg import XZ1_BASE_BODY
from nazarite.config.train_config.xz1.teacher_env_cfg import (
    XZ1_TEACHER_SCAN_HISTORY_LENGTH,
    XZ1_TEACHER_SCAN_UPDATE_PERIOD,
    Nazarite_WMP_HIM_Teacher_XZ1,
)
from nazarite.TGI.xz1.constants import MAX_LAG


def _tgi_failure(env) -> torch.Tensor:
    sim = getattr(env, "_tgi_sim", None)
    if sim is None or sim.extra_termination is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return sim.extra_termination(sim.state())


def _tgi_timeout(env) -> torch.Tensor:
    sim = getattr(env, "_tgi_sim", None)
    if sim is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return sim.ep_len >= sim.episode_s / sim.dt - 1


def Nazarite_TGI_XZ1(
    play: bool = False,
    num_envs: int = 1024,
) -> ManagerBasedRlEnvCfg:
    """Build the XZ1 terrain simulation consumed by the TGI training loop."""
    cfg = Nazarite_WMP_HIM_Teacher_XZ1(
        play=play,
        scan_history_length=XZ1_TEACHER_SCAN_HISTORY_LENGTH,
        scan_update_period=XZ1_TEACHER_SCAN_UPDATE_PERIOD,
    )
    cfg.sim.mujoco.timestep = 0.005
    cfg.decimation = 4
    if not play:
        cfg.scene.num_envs = num_envs
        cfg.episode_length_s = 8.0
        cfg.auto_reset = False
        cfg.rewards = {}
        cfg.events.pop("push_robot", None)
        cfg.events.pop("pd_gains", None)
        cfg.events.pop("effort_limits", None)
        cfg.events.pop("pseudo_inertia", None)
        cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)
        cfg.events["base_com"].params["ranges"] = {
            0: (-0.025, 0.025),
            1: (-0.025, 0.025),
            2: (-0.03, 0.03),
        }
        cfg.events["joint_friction"] = EventTermCfg(
            func=dr.dof_frictionloss,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "operation": "abs",
                "ranges": (0.0, 0.3),
                "shared_random": True,
            },
        )
        cfg.events["joint_armature"] = EventTermCfg(
            func=dr.dof_armature,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "operation": "scale",
                "ranges": (0.7, 1.5),
                "shared_random": True,
            },
        )
        cfg.events["base_added_mass"] = EventTermCfg(
            func=dr.body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(XZ1_BASE_BODY,)),
                "operation": "add",
                "ranges": (-1.0, 3.0),
            },
        )
        robot_cfg = cfg.scene.entities["robot"]
        assert robot_cfg.articulation is not None
        for actuator in robot_cfg.articulation.actuators:
            actuator.delay_max_lag = MAX_LAG
            actuator.delay_hold_prob = 1.0
            actuator.delay_update_period = 100_000
        cfg.terminations = {
            "time_out": TerminationTermCfg(func=envs_mdp.time_out),
            "tgi_timeout": TerminationTermCfg(func=_tgi_timeout, time_out=True),
            "tgi_failure": TerminationTermCfg(func=_tgi_failure),
        }
        cfg.curriculum = {}
        cfg.recorders = {}
        sensors = []
        for sensor in cfg.scene.sensors:
            if getattr(sensor, "name", None) == "feet_ground_contact":
                sensor = replace(sensor, history_length=cfg.decimation)
            sensors.append(sensor)
        cfg.scene.sensors = tuple(sensors)
    return cfg

"""Independent XZ2 MuJoCo environment used by the SuperMimic adapter."""

from copy import deepcopy
from math import log

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import SceneEntityCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import BuiltinSensorCfg, ContactMatch, ContactSensorCfg, ObjRef
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig
from nazarite.config.robot_config.xz2_cfg import (
    XZ2_BASE_BODY,
    XZ2_FOOT_GEOMS,
    get_xz2_cfg,
)

from .config.xz2_supermimic_config import XZ2SuperMimicCfg
from .mdp.terrains import TerrainMap


def make_xz2_supermimic_env_cfg(
    cfg: XZ2SuperMimicCfg | None = None, *, terrain_map: TerrainMap | None = None,
) -> ManagerBasedRlEnvCfg:
    """Build a raw MjLab environment; task state and rewards live in the adapter."""
    cfg = deepcopy(cfg) if cfg is not None else XZ2SuperMimicCfg()
    terrain_map = terrain_map or TerrainMap(cfg.terrain)
    sensors = (
        BuiltinSensorCfg(
            name="root_angmom", sensor_type="subtreeangmom",
            obj=ObjRef(type="body", name=XZ2_BASE_BODY, entity="robot"),
        ),
        ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(
                mode="geom", pattern=XZ2_FOOT_GEOMS, entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="netforce", num_slots=1,
            track_air_time=True, preserve_order=True,
        ),
        ContactSensorCfg(
            name="leg_ground_contact",
            primary=ContactMatch(
                mode="geom",
                pattern=r"^(FL|FR|RR|RL)_(hip|thigh|shank)_link_collision$",
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="none", num_slots=1,
            history_length=2 * cfg.control.decimation,
        ),
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(
                mode="subtree", pattern=XZ2_BASE_BODY, entity="robot"
            ),
            secondary=ContactMatch(
                mode="subtree", pattern=XZ2_BASE_BODY, entity="robot"
            ),
            fields=("found", "force"),
            reduce="maxforce",
            num_slots=1,
            history_length=cfg.control.decimation,
        ),
    )
    scene = SceneCfg(
        entities={"robot": _make_robot_cfg(cfg)},
        terrain=terrain_map.entity_cfg(),
        sensors=sensors,
        num_envs=cfg.env.num_envs,
        extent=cfg.env.scene_extent,
    )
    scale = {
        rf".*_{joint}_joint": value
        for joint, value in cfg.control.action_scales.items()
    }
    stance_targets = {
        name: value + cfg.stance.precompensation[name]
        for name, value in cfg.init_state.default_joint.items()
    }
    actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot", actuator_names=(".*",),
            use_default_offset=False, scale=scale, offset=stance_targets,
        ),
    }
    events = {
        "reset_root": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform, mode="reset",
            params=deepcopy(cfg.reset.base_offset),
        ),
        "reset_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset, mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "position_range": tuple(cfg.reset.joint_offset["position_range"]),
                "velocity_range": tuple(cfg.reset.joint_offset["velocity_range"]),
            },
        ),
    }
    if cfg.domain_randomization.enabled:
        events["push_robot"] = EventTermCfg(
            func=envs_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=tuple(cfg.domain_randomization.push_interval_s),
            params={
                "velocity_range": deepcopy(
                    cfg.domain_randomization.push_velocity_range
                )
            },
        )
    if cfg.domain_randomization.enabled:
        domain = cfg.domain_randomization
        events["foot_friction"] = EventTermCfg(
            func=envs_mdp.dr.geom_friction, mode="startup", params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=XZ2_FOOT_GEOMS),
                "operation": "abs", "ranges": tuple(domain.friction_range),
                "shared_random": True,
            },
        )
        events.update({
            "encoder_bias": EventTermCfg(
                func=envs_mdp.dr.encoder_bias, mode="startup",
                params={"asset_cfg": SceneEntityCfg("robot"),
                        "bias_range": tuple(domain.encoder_bias_range)},
            ),
            "base_com": EventTermCfg(
                func=envs_mdp.dr.body_com_offset, mode="startup", params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=(XZ2_BASE_BODY,)),
                    "operation": "add",
                    "ranges": {axis: tuple(domain.com_range[name])
                               for axis, name in enumerate(("x", "y", "z"))},
                },
            ),
            "pd_gains": EventTermCfg(
                func=envs_mdp.dr.pd_gains, mode="startup", params={
                    "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
                    "operation": "scale", "kp_range": tuple(domain.pd_gain_range),
                    "kd_range": tuple(domain.pd_gain_range),
                },
            ),
            "effort_limits": EventTermCfg(
                func=envs_mdp.dr.effort_limits, mode="startup", params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "operation": "scale",
                    "effort_limit_range": tuple(domain.effort_limit_range),
                },
            ),
            "pseudo_inertia": EventTermCfg(
                func=envs_mdp.dr.pseudo_inertia, mode="startup", params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "alpha_range": tuple(
                        0.5 * log(value)
                        for value in domain.inertia_mass_scale_range
                    ),
                    "distribution": "uniform",
                },
            ),
        })
    sim = SimulationCfg(
        nconmax=cfg.sim.nconmax, njmax=cfg.sim.njmax,
        broadphase=cfg.sim.broadphase,
        mujoco=MujocoCfg(
            timestep=cfg.sim.timestep, solver=cfg.sim.solver,
            iterations=cfg.sim.iterations, ls_iterations=cfg.sim.ls_iterations,
            ccd_iterations=cfg.sim.ccd_iterations, impratio=1.0, cone="pyramidal",
        ),
    )
    return ManagerBasedRlEnvCfg(
        scene=scene, observations={}, actions=actions, events=events,
        commands={}, rewards={}, curriculum={}, metrics={},
        terminations={"time_out": TerminationTermCfg(
            func=envs_mdp.time_out, time_out=True
        )},
        auto_reset=False, decimation=cfg.control.decimation,
        episode_length_s=cfg.env.episode_length_s, seed=cfg.env.seed,
        sim=sim,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot", body_name=XZ2_BASE_BODY,
            distance=cfg.viewer.distance, elevation=cfg.viewer.elevation,
            azimuth=cfg.viewer.azimuth,
        ),
    )


def _make_robot_cfg(cfg: XZ2SuperMimicCfg) -> EntityCfg:
    """Apply this task's reset pose to a fresh copy of the shared XZ2 asset."""
    robot_cfg = get_xz2_cfg()
    robot_cfg.init_state.pos = tuple(cfg.init_state.pos)
    robot_cfg.init_state.joint_pos = deepcopy(cfg.init_state.default_joint)
    robot_cfg.init_state.joint_vel = {r".*": 0.0}
    return robot_cfg

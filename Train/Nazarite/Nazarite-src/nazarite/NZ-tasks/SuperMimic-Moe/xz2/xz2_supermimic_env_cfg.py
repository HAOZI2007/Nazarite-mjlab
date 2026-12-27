"""Independent XZ2 MuJoCo environment used by the SuperMimic adapter."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, log

import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import Entity, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ActionTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import BuiltinSensorCfg, ContactMatch, ContactSensorCfg, ObjRef
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig
from nazarite.config.robot_config.xz2_cfg import (
    XZ2_BASE_BODY,
    XZ2_FOOT_GEOMS,
    get_xz2_cfg,
    xz2_joint_target_limits,
)

from .config.xz2_supermimic_config import XZ2SuperMimicCfg
from .mdp.terrains import TerrainMap


def reset_rough_root(env, env_ids, pose_range, velocity_range, uphill_forward_fraction):
    """共享出生朝向和回合命令掩码，避免重采样命令后丢失越障方向。"""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    terrain = env.scene.terrain
    names = tuple(terrain.cfg.terrain_generator.sub_terrains)
    families = terrain.terrain_types[env_ids]
    directed = (families == names.index("high_wall")) | (
        families == names.index("high_platform")
    )
    # 保留原地形名称，倒金字塔的出生点在底部。
    directed |= (families == names.index("stairs_down")) & (
        torch.rand(env_ids.numel(), device=env.device) < uphill_forward_fraction
    )
    if not hasattr(env, "_xz2_directed_course"):
        env._xz2_directed_course = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
    env._xz2_directed_course[env_ids] = directed
    for ids, ranges in (
        (env_ids[directed], dict(pose_range, yaw=(0.0, 0.0))),
        (env_ids[~directed], pose_range),
    ):
        if ids.numel():
            envs_mdp.reset_root_state_uniform(env, ids, ranges, velocity_range)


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
            history_length=1,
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
    actions: dict[str, ActionTermCfg] = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot", actuator_names=(".*",),
            use_default_offset=True, scale=scale, clip=xz2_joint_target_limits(),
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
    if not terrain_map.plane:
        if not 0 <= cfg.commands.uphill_forward_fraction <= 1:
            raise ValueError("uphill_forward_fraction must be between zero and one")
        events["reset_root"] = EventTermCfg(
            func=reset_rough_root, mode="reset",
            params=dict(
                deepcopy(cfg.reset.base_offset),
                uphill_forward_fraction=cfg.commands.uphill_forward_fraction,
            ),
        )
    if cfg.domain_randomization.enabled:
        events["push_robot"] = EventTermCfg(
            func=envs_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=cfg.domain_randomization.push_interval_s,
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
                    "asset_cfg": SceneEntityCfg("robot", actuator_names=[".*"]),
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


@dataclass(kw_only=True)
class _XZ2RobotCfg(EntityCfg):
    velocity_limit: float | None

    def build(self) -> Entity:
        if self.velocity_limit is None:
            return super().build()
        if not isfinite(self.velocity_limit) or self.velocity_limit <= 0:
            raise ValueError("velocity_limit must be finite and positive")
        return _SpeedLimitedXZ2(self, self.velocity_limit)


class _SpeedLimitedXZ2(Entity):
    """在每个 implicitfast 子步积分后，仅限幅 XZ2 的 12 个转动关节。"""

    def __init__(self, cfg: EntityCfg, limit: float):
        super().__init__(cfg)
        self._speed_limit = limit
        self._pending_reset: torch.Tensor | slice | None = None

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        # 缓存连续切片，避免在每个物理子步做 GPU 索引拷贝。
        def joint_slice(addresses):
            indices = addresses.tolist()
            if len(indices) != 12 or indices != list(range(indices[0], indices[0] + 12)):
                raise ValueError("Expected 12 contiguous XZ2 hinge joints")
            return slice(indices[0], indices[0] + 12)

        self._q_slice = joint_slice(self.indexing.joint_q_adr)
        self._v_slice = joint_slice(self.indexing.joint_v_adr)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        self._pending_reset = slice(None) if env_ids is None else env_ids

    def write_data_to_sim(self) -> None:
        # MjLab 在 reset 后也调用一次 write。该次没有物理步，不能推进其他行的延迟。
        ids = self._pending_reset
        if ids is None:
            return super().write_data_to_sim()
        self._pending_reset = None
        target = self.data.joint_pos_target
        target[ids] = self.data.default_joint_pos[ids] - self.data.encoder_bias[ids]
        # sort_actuators=True，ctrl 顺序与关节一致。融合延迟队列另按组内顺序存放。
        self.write_ctrl_to_sim(target[ids], env_ids=ids)
        for group in self._builtin_group._delayed_groups:
            buffer = group.delay_buffer
            assert buffer is not None
            grouped = target[:, group.target_ids]
            if not buffer.is_initialized:
                buffer.append(grouped)
            else:
                rows = ids if isinstance(ids, torch.Tensor) else torch.arange(
                    target.shape[0], device=target.device
                )[ids]
                buffer.backfill(grouped, rows)

    def update(self, dt: float) -> None:
        data = self.data.data
        velocity = data.qvel[:, self._v_slice]
        limited = velocity.clamp(-self._speed_limit, self._speed_limit)
        # implicitfast 用新速度积分。撤销超速位移，避免只改速度仍能超速转动。
        data.qpos[:, self._q_slice].add_(limited - velocity, alpha=dt)
        velocity.copy_(limited)
        super().update(dt)


def _make_robot_cfg(cfg: XZ2SuperMimicCfg) -> EntityCfg:
    """从任务快照构建位置执行器，随后由 startup 事件施加域随机化。"""
    control = cfg.control
    robot_cfg = _XZ2RobotCfg(**vars(get_xz2_cfg()), velocity_limit=control.velocity_limit)
    assert robot_cfg.articulation is not None
    robot_cfg.articulation.soft_joint_pos_limit_factor = control.soft_joint_pos_limit_factor
    robot_cfg.sort_actuators = True
    robot_cfg.articulation.actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(rf".*_{joint}_joint",),
            stiffness=control.stiffness[joint],
            damping=control.damping[joint],
            effort_limit=control.effort_limit[joint],
            armature=control.armature[joint],
            delay_min_lag=control.delay_min_lag,
            delay_max_lag=control.delay_max_lag,
            delay_hold_prob=control.delay_hold_prob,
            delay_update_period=control.delay_update_period,
            delay_per_env_phase=control.delay_per_env_phase,
        )
        for joint in ("hip", "thigh", "shank")
    )
    x, y, z = cfg.init_state.pos
    robot_cfg.init_state.pos = (x, y, z)
    robot_cfg.init_state.joint_pos = deepcopy(cfg.init_state.default_joint)
    robot_cfg.init_state.joint_vel = {r".*": 0.0}
    return robot_cfg

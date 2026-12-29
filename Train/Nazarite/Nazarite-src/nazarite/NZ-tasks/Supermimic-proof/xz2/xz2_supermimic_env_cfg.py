# Copyright (c) 2026-2027 zh
"""
内容：
    装配XZ2 SuperMimic基础物理环境，具体地形模式由config/env_cfgs.py选择。
"""

from math import log

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import SceneEntityCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig
from nazarite.config.robot_config.xz2_cfg import xz2_joint_target_limits

from .config.xz2_reference_supermimic_config import XZ2ReferenceCfg
from .mdp.parkour import ResetParkourRoot, reset_parkour_joints
from .mdp.state_spec import FOOT_NAMES
from .mdp.terrains import TerrainMap
from .robot import make_robot_cfg


def make_xz2_supermimic_env_cfg(
    cfg: XZ2ReferenceCfg,
    *,
    terrain_map: TerrainMap | None = None,
) -> ManagerBasedRlEnvCfg:
    """返回可直接构造MjLab环境的配置，不复用任何PPO任务内部实现。"""
    terrain_map = terrain_map if terrain_map is not None else TerrainMap(cfg.terrain)

    # ---------- 场景 ----------

    feet = tuple(f"{leg}_foot_link_collision" for leg in FOOT_NAMES)
    sensors = (
        ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(mode="geom", pattern=feet, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
            preserve_order=True,
            history_length=3,
        ),
        ContactSensorCfg(
            name="shank_ground_contact",
            primary=ContactMatch(
                mode="geom",
                pattern=tuple(f"{leg}_shank_link_collision" for leg in FOOT_NAMES),
                entity="robot",
            ),
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=3,
            preserve_order=True,
        ),
        ContactSensorCfg(
            name="base_ground_contact",
            primary=ContactMatch(mode="body", pattern="base_link", entity="robot"),
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=3,
        ),
    )
    scene = SceneCfg(
        entities={"robot": make_robot_cfg(cfg)},
        terrain=terrain_map.entity_cfg(),
        sensors=sensors,
        num_envs=cfg.env.num_envs,
        extent=cfg.env.scene_extent,
    )

    # ---------- 动作 ----------

    action_scales = {
        rf".*_{name}_joint": value for name, value in cfg.control.action_scales.items()
    }
    actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            use_default_offset=True,
            scale=action_scales,
            clip=xz2_joint_target_limits(),
        ),
    }

    # ---------- 重置事件 ----------

    # 任务课程与记忆重置由adapter协调。
    events = {
        "reset_root": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params=cfg.reset.base_offset,
        ),
        "reset_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "position_range": tuple(cfg.reset.joint_offset["position_range"]),
                "velocity_range": tuple(cfg.reset.joint_offset["velocity_range"]),
            },
        ),
    }
    if cfg.terrain.mode == "parkour":
        events["reset_root"] = EventTermCfg(
            func=ResetParkourRoot,
            mode="reset",
            params={**cfg.reset.base_offset, "family_names": terrain_map.family_names},
        )
        events["reset_joints"] = EventTermCfg(
            func=reset_parkour_joints,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "scale_range": tuple(cfg.reset.joint_scale_range),
            },
        )
    if cfg.domain_randomization.enabled:
        domain = cfg.domain_randomization
        for name, axis, distribution, bounds in (
            ("slide", 0, "uniform", domain.friction_range),
            ("spin", 1, "log_uniform", domain.spin_friction_range),
            ("roll", 2, "log_uniform", domain.roll_friction_range),
        ):
            events[f"foot_friction_{name}"] = EventTermCfg(
                func=envs_mdp.dr.geom_friction,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", geom_names=feet),
                    "operation": "abs",
                    "distribution": distribution,
                    "ranges": tuple(bounds),
                    "axes": [axis],
                    "shared_random": True,
                },
            )
        events.update(
            {
                "encoder_bias": EventTermCfg(
                    func=envs_mdp.dr.encoder_bias,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("robot"),
                        "bias_range": tuple(domain.encoder_bias_range),
                    },
                ),
                "base_com": EventTermCfg(
                    func=envs_mdp.dr.body_com_offset,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
                        "operation": "add",
                        "ranges": {
                            axis: tuple(domain.com_range[name])
                            for axis, name in enumerate(("x", "y", "z"))
                        },
                    },
                ),
            }
        )
        if domain.parkour_enabled:
            events.update(
                {
                    "base_mass": EventTermCfg(
                        func=envs_mdp.dr.body_mass,
                        mode="startup",
                        params={
                            "asset_cfg": SceneEntityCfg(
                                "robot", body_names=("base_link",)
                            ),
                            "operation": "add",
                            "ranges": tuple(domain.base_mass_range),
                        },
                    ),
                    "limb_mass": EventTermCfg(
                        func=envs_mdp.dr.pseudo_inertia,
                        mode="startup",
                        params={
                            "asset_cfg": SceneEntityCfg(
                                "robot",
                                body_names=(
                                    ".*_hip_link",
                                    ".*_thigh_link",
                                    ".*_shank_link",
                                ),
                            ),
                            "alpha_range": tuple(
                                0.5 * log(value)
                                for value in domain.limb_mass_scale_range
                            ),
                        },
                    ),
                    "pd_gains": EventTermCfg(
                        func=envs_mdp.dr.pd_gains,
                        mode="startup",
                        params={
                            "asset_cfg": SceneEntityCfg(
                                "robot", actuator_names=(".*",)
                            ),
                            "operation": "scale",
                            "kp_range": tuple(domain.pd_gain_range),
                            "kd_range": tuple(domain.pd_gain_range),
                        },
                    ),
                    "joint_friction": EventTermCfg(
                        func=envs_mdp.dr.joint_friction,
                        mode=domain.joint_parameter_mode,
                        params={
                            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                            "operation": "add",
                            "ranges": tuple(domain.joint_friction_range),
                        },
                    ),
                    "joint_armature": EventTermCfg(
                        func=envs_mdp.dr.joint_armature,
                        mode=domain.joint_parameter_mode,
                        params={
                            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                            "operation": "add",
                            "ranges": tuple(domain.joint_armature_range),
                        },
                    ),
                }
            )
        if domain.push_enabled:
            events["push_robot"] = EventTermCfg(
                func=envs_mdp.push_by_setting_velocity,
                mode="interval",
                is_global_time=True,
                interval_range_s=(domain.push_interval_s, domain.push_interval_s),
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "velocity_range": domain.push_velocity_range,
                },
            )

    # ---------- 终止与任务逻辑边界 ----------

    # 原生环境只判定超时；跌倒等失败由任务模型在reset前统一计算。
    terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
    }
    # 命令、奖励与课程使用本任务TaskModel和adapter，真实／想象共用同一套实现。
    # 保持这些manager为空，防止原生环境重复推进任务或使用另一套奖励。
    commands = {}
    rewards = {}
    curriculum = {}
    metrics = {}

    # ---------- 仿真与视图 ----------

    sim = SimulationCfg(
        nconmax=cfg.sim.nconmax,
        njmax=cfg.sim.njmax,
        broadphase=cfg.sim.broadphase,
        mujoco=MujocoCfg(
            timestep=cfg.sim.timestep,
            solver=cfg.sim.solver,
            iterations=cfg.sim.iterations,
            ls_iterations=cfg.sim.ls_iterations,
            ccd_iterations=cfg.sim.ccd_iterations,
            impratio=1.0,
            cone="pyramidal",
        ),
    )
    viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.ASSET_BODY,
        entity_name="robot",
        body_name="base_link",
        distance=cfg.viewer.distance,
        elevation=cfg.viewer.elevation,
        azimuth=cfg.viewer.azimuth,
    )

    # ---------- 组装 ----------

    return ManagerBasedRlEnvCfg(
        scene=scene,
        # adapter在真实步进后提取任务状态；本体、特权观测和历史只有任务模型一处定义。
        observations={},
        actions=actions,
        events=events,
        commands=commands,
        rewards=rewards,
        curriculum=curriculum,
        metrics=metrics,
        terminations=terminations,
        auto_reset=False,
        decimation=cfg.control.decimation,
        episode_length_s=cfg.env.episode_length_s,
        seed=cfg.env.seed,
        sim=sim,
        viewer=viewer,
    )

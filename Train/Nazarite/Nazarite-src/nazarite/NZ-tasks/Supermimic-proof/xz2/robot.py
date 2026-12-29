"""XZ2 位置执行器、延迟重置和速度上限，与 SuperMimic-Moe 保持一致。"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import Entity, EntityCfg
from nazarite.config.robot_config.xz2_cfg import get_xz2_cfg

from .config.xz2_reference_supermimic_config import XZ2ReferenceCfg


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
            if len(indices) != 12 or indices != list(
                range(indices[0], indices[0] + 12)
            ):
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
                rows = (
                    ids
                    if isinstance(ids, torch.Tensor)
                    else torch.arange(target.shape[0], device=target.device)[ids]
                )
                buffer.backfill(grouped, rows)

    def update(self, dt: float) -> None:
        data = self.data.data
        velocity = data.qvel[:, self._v_slice]
        limited = velocity.clamp(-self._speed_limit, self._speed_limit)
        # implicitfast 用新速度积分。撤销超速位移，避免只改速度仍能超速转动。
        data.qpos[:, self._q_slice].add_(limited - velocity, alpha=dt)
        velocity.copy_(limited)
        super().update(dt)


def make_robot_cfg(cfg: XZ2ReferenceCfg) -> EntityCfg:
    """从任务快照构建位置执行器，随后由 startup 事件施加域随机化。"""
    control = cfg.control
    robot_cfg = _XZ2RobotCfg(
        **vars(get_xz2_cfg()), velocity_limit=control.velocity_limit
    )
    assert robot_cfg.articulation is not None
    robot_cfg.articulation.soft_joint_pos_limit_factor = (
        control.soft_joint_pos_limit_factor
    )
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

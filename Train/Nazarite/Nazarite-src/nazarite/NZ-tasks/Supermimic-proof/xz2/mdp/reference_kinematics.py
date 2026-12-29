# Copyright (c) 2026-2027 zh
"""内容：依据真实 XZ2 MJCF，以同一广义状态计算髋、膝、足位置和足速。

父子树递推移植自 BlinkMimic d264658 的 src/blinkmimic/kinematics.py，
并按本项目足端 site 增加刚体偏置的位置及速度运输。许可见 LICENSE_blinkmimic。
"""

from __future__ import annotations

import mujoco
import torch
from torch import nn

from nazarite.config.robot_config.xz2_cfg import XZ2_XML

from .reference_rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat
from .state_spec import FOOT_NAMES, JOINT_NAMES


class XZ2Kinematics(nn.Module):
    """当前参考 XZ2 的可微正运动学；几何常量从资产读取并注册为 buffer。"""

    def __init__(self, device="cpu"):
        super().__init__()
        model = mujoco.MjModel.from_xml_path(str(XZ2_XML))
        # XZ2 足端 site 挂在固定连杆，先将它折算到小腿坐标系。
        parts = ("hip", "thigh", "shank")
        bodies = [
            model.body(f"{leg}_{part}_link").id for leg in FOOT_NAMES for part in parts
        ]
        joints = [model.joint(name).id for name in JOINT_NAMES]
        feet = [model.body(f"{leg}_foot_link").id for leg in FOOT_NAMES]
        sites = [model.site(leg).id for leg in FOOT_NAMES]

        def tensor(data):
            return torch.tensor(data, dtype=torch.float32, device=device)

        self.register_buffer("axes", tensor(model.jnt_axis[joints]).reshape(4, 3, 3))
        self.register_buffer("offsets", tensor(model.body_pos[bodies]).reshape(4, 3, 3))
        self.register_buffer(
            "rotations",
            quat_to_mat(tensor(model.body_quat[bodies])).reshape(4, 3, 3, 3),
        )
        site_offsets = tensor(model.body_pos[feet]) + mv3(
            quat_to_mat(tensor(model.body_quat[feet])), tensor(model.site_pos[sites])
        )
        self.register_buffer("site_offsets", site_offsets)

    def foot_yaw(self, rotation, joints):
        """四腿按三级链并行恢复shank航向，各腿仍使用各自MJCF常量。"""
        axes = self.axes
        rotations = self.rotations
        angles = joints.reshape(joints.shape[:-1] + (4, 3))
        feet = rotation.unsqueeze(-3)
        for level in range(3):
            offset = mm3(feet, rotations[:, level])
            feet = mm3(offset, axis_angle_to_mat(axes[:, level], angles[..., level]))
        return torch.atan2(feet[..., 1, 0], feet[..., 0, 0])

    def _shank_state(self, p, R, v, w, q, qd):
        """四腿并行恢复髋、膝和 shank 刚体的位置、姿态及速度，保留前置批次维度。

        p/R/v/w 是根部世界位置、旋转、线速度与角速度；q/qd 为 JOINT_NAMES
        顺序的真实关节角和速度。几何 buffer 与输入应在同一设备和精度。
        """
        axes = self.axes
        offsets = self.offsets
        rotations = self.rotations
        angles = q.reshape(q.shape[:-1] + (4, 3))
        rates = qd.reshape(qd.shape[:-1] + (4, 3))
        position, rotation = p.unsqueeze(-2), R.unsqueeze(-3)
        velocity, angular = v.unsqueeze(-2), w.unsqueeze(-2)
        limbs, segments = [], []
        for level in range(3):
            displacement = mv3(rotation, offsets[:, level])
            position = position + displacement
            rotation_offset = mm3(rotation, rotations[:, level])
            rotation = mm3(
                rotation_offset, axis_angle_to_mat(axes[:, level], angles[..., level])
            )
            spin = mv3(rotation_offset, axes[:, level]) * rates[..., level, None]
            omega = angular + spin
            segments.append((displacement, spin))
            velocity = velocity + torch.cross(angular, displacement, dim=-1)
            angular = omega
            if level > 0:
                limbs.append(position)
        return limbs, position, rotation, velocity, angular, segments

    def forward(self, p, R, v, w, q, qd):
        """四腿并行恢复髋、膝、足位置与足速。"""
        return self.forward_from_shank(self._shank_state(p, R, v, w, q, qd))

    def forward_from_shank(self, shank):
        """共享四腿链结果，产出髋、膝、足和足速。"""
        limbs, position, rotation, velocity, angular, _ = shank
        displacement = mv3(rotation, self.site_offsets)
        feet = position + displacement
        foot_velocities = velocity + torch.cross(angular, displacement, dim=-1)
        return torch.cat((*limbs, feet), dim=-2), foot_velocities

    def foot_volume_points(self, p, R, v, w, q, qd, volume_offsets):
        """每足四点在 shank 系相对 site 偏移，刚体运输得到世界位置与速度。"""
        return self.volume_from_shank(
            self._shank_state(p, R, v, w, q, qd), volume_offsets
        )

    def volume_from_shank(self, shank, volume_offsets):
        """复用同一shank状态生成每足四个体积点。"""
        _, position, rotation, velocity, angular, _ = shank
        displacement = mv3(
            rotation.unsqueeze(-3), self.site_offsets[:, None] + volume_offsets
        )
        points = position.unsqueeze(-2) + displacement
        velocities = velocity.unsqueeze(-2) + torch.cross(
            angular.unsqueeze(-2), displacement, dim=-1
        )
        return points.flatten(-3, -2), velocities.flatten(-3, -2)

    def world_volume_from_shank(self, shank, p, v, w, volume_offsets):
        """复用关节旋转，按原世界FK逐段相加，保留远场坐标的浮点顺序。"""
        _, _, rotation, _, _, segments = shank
        position, velocity, angular = p.unsqueeze(-2), v.unsqueeze(-2), w.unsqueeze(-2)
        for displacement, spin in segments:
            position = position + displacement
            velocity = velocity + torch.cross(angular, displacement, dim=-1)
            angular = angular + spin
        displacement = mv3(
            rotation.unsqueeze(-3), self.site_offsets[:, None] + volume_offsets
        )
        points = position.unsqueeze(-2) + displacement
        velocities = velocity.unsqueeze(-2) + torch.cross(
            angular.unsqueeze(-2), displacement, dim=-1
        )
        return points.flatten(-3, -2), velocities.flatten(-3, -2)

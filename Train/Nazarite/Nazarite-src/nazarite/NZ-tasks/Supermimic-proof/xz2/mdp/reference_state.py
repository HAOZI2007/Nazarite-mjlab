# Copyright (c) 2026-2027 zh
"""内容：定义XZ2派生物理视图；完整状态在视图末尾追加四元数，由任务确定其位置。"""

import torch
from torch import Tensor

HEIGHT = slice(0, 1)
GRAVITY = slice(1, 4)
VELOCITY_HEADING = slice(4, 7)
ANGULAR_BODY = slice(7, 10)
JOINT_OFFSET = slice(10, 22)
JOINT_VELOCITY = slice(22, 34)
HIPS = slice(34, 46)
KNEES = slice(46, 58)
FEET = slice(58, 70)
ROBOT_STATE = slice(0, 70)
POSE = slice(70, 73)
JOINT_ACCELERATION = slice(73, 85)
FOOT_VELOCITY_XY = slice(85, 93)
CONTACT_FOUND = slice(93, 97)
FOOT_CONTACT_FORCE = slice(97, 109)  # 世界系作用于机器人足端的接触力。
JOINT_TORQUE = slice(109, 121)
SHANK_CONTACT_FORCE = slice(121, 125)
BASE_CONTACT_FORCE = slice(125, 126)
COMPUTED_TORQUE = slice(126, 138)
FOOT_HISTORY_CONTACT = slice(138, 142)
STUMBLE_EVENT = slice(142, 143)  # 真实端为任意足绊脚标签，想象端为事件概率。
SHANK_CONTACT_EVENT = slice(143, 147)  # 四条小腿的非期望接触标签或概率。
CONTACT_EVENTS = slice(142, 147)
AUXILIARY = slice(73, 147)
PHYSICAL_DIM = 147
# 残差网络布局：位置／旋转修正、速度增量、关节修正／速度增量，共36维；随后是独立辅助量。
GENERALIZED_DELTA_DIM = 36
MODEL_CONTACT = slice(48, 52)
MODEL_HISTORY_CONTACT = slice(93, 97)
MODEL_EVENTS = slice(97, 102)
CONTEXT_COM = slice(13, 16)


def yaw_rotate_inverse(vector: Tensor, yaw: Tensor) -> Tensor:
    """绕世界z轴逆旋转；支持[B,3]及[B,K,3]向量。"""
    cosine, sine = yaw.cos(), yaw.sin()
    return torch.stack(
        (
            cosine * vector[..., 0] + sine * vector[..., 1],
            -sine * vector[..., 0] + cosine * vector[..., 1],
            vector[..., 2],
        ),
        -1,
    )


def pose_delta(before: Tensor, after: Tensor) -> Tensor:
    """位置增量在起点yaw系表达，角增量映射到[-pi,pi]。"""
    difference = after - before
    yaw = before[..., 2]
    return torch.stack(
        (
            yaw.cos() * difference[..., 0] + yaw.sin() * difference[..., 1],
            -yaw.sin() * difference[..., 0] + yaw.cos() * difference[..., 1],
            torch.atan2(difference[..., 2].sin(), difference[..., 2].cos()),
        ),
        -1,
    )


def apply_pose_delta(pose: Tensor, delta: Tensor) -> Tensor:
    yaw = pose[..., 2]
    return torch.stack(
        (
            pose[..., 0] + yaw.cos() * delta[..., 0] - yaw.sin() * delta[..., 1],
            pose[..., 1] + yaw.sin() * delta[..., 0] + yaw.cos() * delta[..., 1],
            yaw + delta[..., 2],
        ),
        -1,
    )


def body_planar_velocity(physical: Tensor) -> Tensor:
    """由heading速度及单位重力恢复body-xy；保留机身倾斜引起的速度投影。"""
    gravity = physical[..., GRAVITY]
    gx, gy, gz = gravity.unbind(-1)
    cosine_pitch = gravity[..., 1:].norm(dim=-1).clamp_min(1e-6)
    velocity = physical[..., VELOCITY_HEADING]
    body_x = cosine_pitch * velocity[..., 0] - gx * velocity[..., 2]
    body_y = (
        -gx * gy / cosine_pitch * velocity[..., 0]
        - gz / cosine_pitch * velocity[..., 1]
        - gy * velocity[..., 2]
    )
    return torch.stack((body_x, body_y), -1)


def body_vertical_velocity(physical: Tensor) -> Tensor:
    """由heading速度与机身重力恢复body-z速度；倾斜时不能直接取world-z。"""
    gravity = physical[..., GRAVITY]
    gx, gy, gz = gravity.unbind(-1)
    # heading以机身x轴的水平投影定向，norm(g_yz)对应非负cos(pitch)。
    cosine_pitch = gravity[..., 1:].norm(dim=-1).clamp_min(1e-6)
    body_z_heading = torch.stack((-gx * gz / cosine_pitch, gy / cosine_pitch, -gz), -1)
    return (physical[..., VELOCITY_HEADING] * body_z_heading).sum(-1)

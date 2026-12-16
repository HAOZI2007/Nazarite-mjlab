"""Estimator-frame construction shared by imagined rollouts and tests."""

from __future__ import annotations

import torch


def frame_from_states(
    previous_state,
    state,
    applied_target: torch.Tensor,
    default_joint_pos: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Build the 57-D IMU/joint frame from consecutive TGI states."""
    _, _, previous_velocity, _, _, _ = previous_state
    _, rotation, velocity, angular_velocity, joint_pos, joint_vel = state
    rotation_t = rotation.transpose(-1, -2)
    acceleration_world = (velocity - previous_velocity) / dt
    gravity_world = acceleration_world.new_zeros(acceleration_world.shape)
    gravity_world[..., 2] = -9.80665
    imu_acc = (rotation_t @ (acceleration_world - gravity_world).unsqueeze(-1)).squeeze(
        -1
    ) / 9.80665
    imu_gyro = (rotation_t @ angular_velocity.unsqueeze(-1)).squeeze(-1)
    gravity = -rotation[..., 2, :]
    q = joint_pos - default_joint_pos
    qd = joint_vel
    target = applied_target
    return torch.cat(
        (
            imu_acc,
            imu_gyro,
            gravity,
            torch.cos(q),
            torch.sin(q),
            qd,
            target,
        ),
        dim=-1,
    )

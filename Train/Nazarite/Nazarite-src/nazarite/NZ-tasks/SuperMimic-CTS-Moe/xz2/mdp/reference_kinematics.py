"""Differentiable forward kinematics built from the local XZ2 MJCF."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor, nn

from nazarite.config.robot_config.xz2_cfg import XZ2_XML

from .reference_rotations import mv3, quat_to_mat
from .state_spec import FOOT_NAMES


class XZ2Kinematics(nn.Module):
    """Compute link and foot positions for the XZ2 joint ordering."""

    def __init__(self, device="cpu"):
        super().__init__()
        model = mujoco.MjModel.from_xml_path(str(XZ2_XML))
        legs = []
        for leg in FOOT_NAMES:
            body_ids = [model.body(f"{leg}_{part}_link").id
                        for part in ("hip", "thigh", "shank", "foot")]
            joint_ids = [model.joint(f"{leg}_{part}_joint").id
                         for part in ("hip", "thigh", "shank")]
            site_id = model.site(leg).id
            legs.append((body_ids, joint_ids, site_id))

        offsets = np.stack([[model.body_pos[body] for body in bodies] for bodies, _, _ in legs])
        body_rotations = np.stack([
            [model.body_quat[body] for body in bodies] for bodies, _, _ in legs
        ])
        axes = np.stack([[model.jnt_axis[joint] for joint in joints] for _, joints, _ in legs])
        site_offsets = np.stack([model.site_pos[site] for _, _, site in legs])
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.float32, device=device))
        quaternions = torch.tensor(body_rotations, dtype=torch.float32, device=device)
        self.register_buffer("body_rotations", quat_to_mat(quaternions))
        self.register_buffer("axes", torch.tensor(axes, dtype=torch.float32, device=device))
        self.register_buffer("site_offsets", torch.tensor(site_offsets, dtype=torch.float32, device=device))

    @staticmethod
    def _axis_rotation(axis: Tensor, angle: Tensor) -> Tensor:
        """Rodrigues rotation with batch and leg dimensions."""
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        x, y, z = axis.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(
            axis.shape[:-1] + (3, 3)
        )
        identity = torch.eye(3, device=axis.device, dtype=axis.dtype).expand_as(skew)
        sine = angle.sin()[..., None, None]
        cosine = angle.cos()[..., None, None]
        return identity + sine * skew + (1 - cosine) * (skew @ skew)

    def forward(
        self, position: Tensor, rotation: Tensor, linear_velocity: Tensor,
        angular_velocity: Tensor, joint_position: Tensor, joint_velocity: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch = position.shape[0]
        q = joint_position.reshape(batch, 4, 3)
        qd = joint_velocity.reshape(batch, 4, 3)
        pos = position[:, None, :].expand(-1, 4, -1)
        rot = rotation[:, None, :, :].expand(-1, 4, -1, -1)
        vel = linear_velocity[:, None, :].expand(-1, 4, -1)
        omega = angular_velocity[:, None, :].expand(-1, 4, -1)
        selected_links = []

        for level in range(3):
            displacement = mv3(rot, self.offsets[None, :, level])
            pos = pos + displacement
            vel = vel + torch.cross(omega, displacement, dim=-1)
            zero_rotation = rot @ self.body_rotations[None, :, level]
            axis_world = mv3(zero_rotation, self.axes[None, :, level])
            omega = omega + axis_world * qd[:, :, level, None]
            rot = zero_rotation @ self._axis_rotation(
                self.axes[None, :, level], q[:, :, level]
            )
            if level >= 1:
                selected_links.append(pos)

        foot_displacement = mv3(rot, self.offsets[None, :, 3])
        foot_rotation = rot @ self.body_rotations[None, :, 3]
        site_displacement = mv3(foot_rotation, self.site_offsets[None])
        feet = pos + foot_displacement + site_displacement
        feet_velocity = (
            vel
            + torch.cross(omega, foot_displacement + site_displacement, dim=-1)
        )
        links = torch.cat((selected_links[0], selected_links[1], feet), dim=1)
        return links, feet_velocity

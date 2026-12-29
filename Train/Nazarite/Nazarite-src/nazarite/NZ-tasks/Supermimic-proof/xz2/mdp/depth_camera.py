# Copyright (c) 2026-2027 zh
"""内容：构建单共享静态地形 Warp 三角网格与 D435i 针孔深度光追相机（20 Hz + 延迟历史）。

参考来源：
    - proof-loco@2cc6875: proof_parkour/.../vanilla_vision_parkour_env_cfg.py (D435i 外参、FOV 与 20 Hz 队列)
    - LocoLab@6366ab7: delayed_visualizable_image 与 randomize_ray_offsets
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
import warp as wp
from torch import Tensor

from .depth_noise import DepthNoisePipeline
from .reference_rotations import quat_to_mat

# ---------- Warp 静态网格针孔深度光追核 ----------


@wp.kernel
def _raycast_planar_depth_kernel(
    mesh_id: wp.uint64,
    cam_pos: wp.array(dtype=wp.vec3),
    cam_rot: wp.array(dtype=wp.mat33),
    ray_dirs: wp.array(dtype=wp.vec3),
    max_dist: float,
    depth_out: wp.array2d(dtype=float),
):
    """计算到相机像平面的平面深度 distance_to_image_plane，未命中与超距均写入 max_dist。"""
    env_id, pix_id = wp.tid()
    rd_local = ray_dirs[pix_id]
    rd_world = cam_rot[env_id] @ rd_local
    cos_z = -rd_local[2]
    max_t = max_dist / cos_z
    hit = wp.mesh_query_ray(mesh_id, cam_pos[env_id], rd_world, max_t)
    if hit.result:
        planar = hit.t * cos_z
        depth_out[env_id, pix_id] = wp.min(planar, max_dist)
    else:
        depth_out[env_id, pix_id] = max_dist


# ---------- 静态地形三角网格提取 ----------

_BOX_CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=np.float32,
)
_BOX_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ],
    dtype=np.int32,
)


def _hfield_triangles(
    heights: np.ndarray, sx: float, sy: float, sz_base: float
) -> tuple[np.ndarray, np.ndarray]:
    """生成高度场顶面三角网（对齐 MuJoCo 对角剖分）并封闭四周裙边，避免水平射线漏穿。"""
    nr, nc = heights.shape
    xs = np.linspace(-sx, sx, nc, dtype=np.float32)
    ys = np.linspace(-sy, sy, nr, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    top_verts = np.stack((gx, gy, heights), axis=-1).reshape(-1, 3)

    idx = np.arange(nr * nc, dtype=np.int32).reshape(nr, nc)
    i00, i01 = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    i10, i11 = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    top_faces = np.vstack(
        (np.stack((i00, i01, i11), axis=-1), np.stack((i00, i11, i10), axis=-1))
    )

    # 逆时针边界顶点索引，向下挤出至 -sz_base 封闭四个立面。
    boundary = np.concatenate(
        (
            idx[0, :],
            idx[1:, -1],
            idx[-1, -2::-1],
            idx[-2:0:-1, 0],
        )
    )
    bottom_verts = top_verts[boundary].copy()
    bottom_verts[:, 2] = -sz_base
    lower = np.arange(len(boundary), dtype=np.int32) + len(top_verts)
    nxt = np.roll(np.arange(len(boundary), dtype=np.int32), -1)
    side_faces = np.vstack(
        (
            np.column_stack((boundary, lower, boundary[nxt])),
            np.column_stack((boundary[nxt], lower, lower[nxt])),
        )
    )
    return np.vstack((top_verts, bottom_verts)), np.vstack((top_faces, side_faces))


def build_static_terrain_mesh(
    mj_model: mujoco.MjModel,
) -> tuple[np.ndarray, np.ndarray]:
    """从编译后 MuJoCo 模型提取全部 terrain 刚体几何，合成为单份静态三角网（不含机器人几何）。"""
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_kinematics(mj_model, mj_data)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_offset = 0

    for gid in range(mj_model.ngeom):
        body_name = mj_model.body(mj_model.geom_bodyid[gid]).name
        if body_name != "terrain" and not body_name.endswith("/terrain"):
            continue
        pos = mj_data.geom_xpos[gid].astype(np.float32)
        rot = mj_data.geom_xmat[gid].reshape(3, 3).astype(np.float32)
        gtype = mj_model.geom_type[gid]
        if gtype == mujoco.mjtGeom.mjGEOM_BOX:
            sz = mj_model.geom_size[gid].astype(np.float32)
            verts = (_BOX_CORNERS * sz) @ rot.T + pos
            faces = _BOX_FACES + v_offset
        elif gtype == mujoco.mjtGeom.mjGEOM_HFIELD:
            hid = int(mj_model.geom_dataid[gid])
            nr, nc = int(mj_model.hfield_nrow[hid]), int(mj_model.hfield_ncol[hid])
            adr = int(mj_model.hfield_adr[hid])
            sx, sy, sz_top, sz_base = mj_model.hfield_size[hid].astype(np.float32)
            heights = (
                mj_model.hfield_data[adr : adr + nr * nc]
                .reshape(nr, nc)
                .astype(np.float32)
                * sz_top
            )
            local_v, local_f = _hfield_triangles(
                heights, float(sx), float(sy), float(sz_base)
            )
            verts = local_v @ rot.T + pos
            faces = local_f + v_offset
        elif gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(mj_model.geom_dataid[gid])
            va, vn = int(mj_model.mesh_vertadr[mid]), int(mj_model.mesh_vertnum[mid])
            fa, fn = int(mj_model.mesh_faceadr[mid]), int(mj_model.mesh_facenum[mid])
            verts = mj_model.mesh_vert[va : va + vn].astype(np.float32) @ rot.T + pos
            faces = mj_model.mesh_face[fa : fa + fn].astype(np.int32) + v_offset
        elif gtype == mujoco.mjtGeom.mjGEOM_PLANE:
            sx, sy = (
                float(mj_model.geom_size[gid, 0]),
                float(mj_model.geom_size[gid, 1]),
            )
            half_x = sx if sx > 0.0 else 500.0
            half_y = sy if sy > 0.0 else 500.0
            local_v = np.array(
                [
                    [-half_x, -half_y, 0.0],
                    [half_x, -half_y, 0.0],
                    [half_x, half_y, 0.0],
                    [-half_x, half_y, 0.0],
                ],
                dtype=np.float32,
            )
            verts = local_v @ rot.T + pos
            faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32) + v_offset
        else:
            continue
        verts_list.append(verts)
        faces_list.append(faces)
        v_offset += len(verts)

    return np.concatenate(verts_list, axis=0), np.concatenate(
        faces_list, axis=0
    ).ravel()


# ---------- 旋转与针孔射线工具 ----------


def _euler_xyz_to_mat(roll: Tensor, pitch: Tensor, yaw: Tensor) -> Tensor:
    """将 XYZ 欧拉角（弧度，[N]）转为旋转矩阵 [N, 3, 3]，匹配 Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
    cr, sr = roll.cos(), roll.sin()
    cp, sp = pitch.cos(), pitch.sin()
    cy, sy = yaw.cos(), yaw.sin()
    row0 = torch.stack(
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr), dim=-1
    )
    row1 = torch.stack(
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr), dim=-1
    )
    row2 = torch.stack((-sp, cp * sr, cp * cr), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _pinhole_ray_directions(
    width: int, height: int, hfov_deg: float, vfov_deg: float, device: torch.device
) -> Tensor:
    """生成相机局部坐标系（-Z 前、+X 右、+Y 上）像素中心单位射线 [H*W, 3]，行主序由上至下、由左至右。"""
    u = (
        (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width * 2.0
        - 1.0
    ) * math.tan(math.radians(hfov_deg) * 0.5)
    v = (
        1.0
        - (torch.arange(height, device=device, dtype=torch.float32) + 0.5)
        / height
        * 2.0
    ) * math.tan(math.radians(vfov_deg) * 0.5)
    grid_u, grid_v = torch.meshgrid(u, v, indexing="xy")
    dirs = torch.stack(
        (
            grid_u.reshape(-1),
            grid_v.reshape(-1),
            -torch.ones(width * height, device=device),
        ),
        dim=-1,
    )
    return dirs / dirs.norm(dim=-1, keepdim=True)


# ---------- D435i 深度相机与延迟历史管理 ----------


class DepthRayCasterCamera:
    """共享单份静态地形 wp.Mesh 的 GPU 深度相机，内含外参随机化、6 级噪声与 20 Hz 延迟历史。"""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        cam_cfg,
        noise_cfg,
        corruption_cfg,
        num_envs: int,
        device: torch.device,
        *,
        play: bool = False,
    ):
        wp.init()
        self.cam_cfg = cam_cfg
        self.num_envs = num_envs
        self.device = device
        self.wp_device = str(device)
        self.play = play
        self.raw_width = cam_cfg.width
        self.raw_height = cam_cfg.height
        self.num_rays = self.raw_width * self.raw_height
        self.max_distance = float(cam_cfg.max_distance)
        self.update_period = float(cam_cfg.update_period)
        self.history_length = int(cam_cfg.history_length)
        self.history_skip = int(cam_cfg.history_skip_frames)
        self.num_output_frames = int(cam_cfg.num_output_frames)
        self.delay_min, self.delay_max = cam_cfg.delay_range

        # 一次性构建并上传单份静态地形 wp.Mesh，所有并行环境共享。
        verts, faces = build_static_terrain_mesh(mj_model)
        self._wp_points = wp.array(verts, dtype=wp.vec3, device=self.wp_device)
        self._wp_indices = wp.array(faces, dtype=wp.int32, device=self.wp_device)
        self.mesh = wp.Mesh(points=self._wp_points, indices=self._wp_indices)

        # 相机局部射线与名义外参（+X 前、+Y 左、+Z 上 -> 相机 -Z 前、+X 右、+Y 上）。
        self._ray_dirs = _pinhole_ray_directions(
            self.raw_width, self.raw_height, cam_cfg.hfov_deg, cam_cfg.vfov_deg, device
        )
        self._wp_ray_dirs = wp.from_torch(self._ray_dirs, dtype=wp.vec3)
        base_from_cam0 = torch.tensor(
            [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
            device=device,
        )

        nominal_pos = (
            torch.tensor(cam_cfg.pos, dtype=torch.float32, device=device)
            .expand(num_envs, 3)
            .clone()
        )
        roll = torch.zeros(num_envs, dtype=torch.float32, device=device)
        pitch = torch.full(
            (num_envs,),
            math.radians(cam_cfg.pitch_deg),
            dtype=torch.float32,
            device=device,
        )
        yaw = torch.zeros(num_envs, dtype=torch.float32, device=device)
        if not play:
            p_lo, p_hi = cam_cfg.extrinsic_pos_range
            ry_lo, ry_hi = (
                math.radians(cam_cfg.extrinsic_roll_yaw_deg[0]),
                math.radians(cam_cfg.extrinsic_roll_yaw_deg[1]),
            )
            pt_lo, pt_hi = (
                math.radians(cam_cfg.extrinsic_pitch_deg[0]),
                math.radians(cam_cfg.extrinsic_pitch_deg[1]),
            )
            nominal_pos.add_(torch.empty_like(nominal_pos).uniform_(p_lo, p_hi))
            roll.add_(torch.empty_like(roll).uniform_(ry_lo, ry_hi))
            pitch.add_(torch.empty_like(pitch).uniform_(pt_lo, pt_hi))
            yaw.add_(torch.empty_like(yaw).uniform_(ry_lo, ry_hi))
        self.cam_pos_b = nominal_pos
        self.cam_rot_b = _euler_xyz_to_mat(roll, pitch, yaw) @ base_from_cam0

        self.noise_pipeline = DepthNoisePipeline(
            noise_cfg, corruption_cfg, num_envs, device, play=play
        )
        top, bottom, left, right = noise_cfg.crop
        self.out_height = self.raw_height - top - bottom
        self.out_width = self.raw_width - left - right

        # 20 Hz 环形历史缓冲，_head 指向最新帧。
        self._depth_history = torch.zeros(
            (num_envs, self.history_length, self.out_height, self.out_width),
            dtype=torch.float32,
            device=device,
        )
        self._valid_mask_history = torch.ones(
            (num_envs, self.history_length, 1), dtype=torch.float32, device=device
        )
        self._delay_frames = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._frame_offsets = torch.arange(
            (self.num_output_frames - 1) * self.history_skip,
            -1,
            -self.history_skip,
            device=device,
            dtype=torch.long,
        )
        self._all_ids = torch.arange(num_envs, device=device, dtype=torch.long)
        self._raw_buffer = torch.empty(
            (num_envs, self.num_rays), dtype=torch.float32, device=device
        )
        self._timer = 0.0
        self._head = 0

    def _raycast_subset(
        self, env_ids: Tensor, base_pos_w: Tensor, base_quat_w: Tensor
    ) -> Tensor:
        """为 env_ids 渲染原始平面深度 [M, H_raw, W_raw]（米）。"""
        count = env_ids.shape[0]
        base_rot_w = quat_to_mat(base_quat_w[env_ids])
        cam_pos_w = (
            base_pos_w[env_ids]
            + (base_rot_w @ self.cam_pos_b[env_ids].unsqueeze(-1)).squeeze(-1)
        ).contiguous()
        cam_rot_w = (base_rot_w @ self.cam_rot_b[env_ids]).contiguous()
        out = self._raw_buffer[:count]
        stream = (
            wp.stream_from_torch(torch.cuda.current_stream(self.device))
            if self.device.type == "cuda"
            else None
        )
        wp.launch(
            _raycast_planar_depth_kernel,
            dim=(count, self.num_rays),
            inputs=[
                self.mesh.id,
                wp.from_torch(cam_pos_w, dtype=wp.vec3),
                wp.from_torch(cam_rot_w, dtype=wp.mat33),
                self._wp_ray_dirs,
                self.max_distance,
                wp.from_torch(out),
            ],
            device=self.wp_device,
            stream=stream,
        )
        return out.view(count, self.raw_height, self.raw_width)

    @torch.no_grad()
    def reset(self, env_ids: Tensor, base_pos_w: Tensor, base_quat_w: Tensor) -> None:
        """重置指定环境的噪声突发、延迟帧数，并用首帧填满全部 4 帧历史缓冲。"""
        self.noise_pipeline.reset(env_ids)
        if env_ids.shape[0] == self.num_envs:
            self._timer = 0.0
            self._head = 0
        if self.play:
            self._delay_frames[env_ids] = 0
        else:
            self._delay_frames[env_ids] = torch.randint(
                self.delay_min,
                self.delay_max + 1,
                (env_ids.shape[0],),
                device=self.device,
            )
        raw = self._raycast_subset(env_ids, base_pos_w, base_quat_w)
        # 首帧初始化使用干净裁剪归一化深度，避免第 0 帧突发导致初始历史全黑。
        frame, valid = self.noise_pipeline(raw, env_ids, apply_stochastic=False)
        self._depth_history[env_ids] = frame.unsqueeze(1).expand(
            -1, self.history_length, -1, -1
        )
        self._valid_mask_history[env_ids] = valid.unsqueeze(1).expand(
            -1, self.history_length, -1
        )

    @torch.no_grad()
    def update(self, dt: float, base_pos_w: Tensor, base_quat_w: Tensor) -> bool:
        """按 20 Hz 节拍批量刷新全环境深度与噪声历史；未到周期时直接跳过光追。"""
        self._timer += dt
        if self._timer < self.update_period - 1.0e-6:
            return False
        self._timer -= self.update_period
        raw = self._raycast_subset(self._all_ids, base_pos_w, base_quat_w)
        frame, valid = self.noise_pipeline(raw, self._all_ids, apply_stochastic=True)
        self._head = (self._head + 1) % self.history_length
        self._depth_history[:, self._head].copy_(frame)
        self._valid_mask_history[:, self._head].copy_(valid)
        return True

    @torch.no_grad()
    def get_observation(self) -> tuple[Tensor, Tensor]:
        """返回两帧延迟深度 [N, 2, 23, 44]（旧帧在前）及与最新帧对齐的有效掩码 [N, 1]。"""
        indices = (
            self._head
            - self._frame_offsets.unsqueeze(0)
            - self._delay_frames.unsqueeze(1)
        ) % self.history_length
        batch = self._all_ids.unsqueeze(1)
        depth_stack = self._depth_history[batch, indices]
        valid_mask = self._valid_mask_history[self._all_ids, indices[:, -1]]
        return depth_stack, valid_mask

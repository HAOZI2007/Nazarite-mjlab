"""MJLab XZ1 implementation of the simulator contract used by TGI."""

from __future__ import annotations

import math
from collections.abc import Callable

import mujoco
import numpy as np
import torch

from nazarite.config.robot_config.xz1_cfg import XZ1_FOOT_GEOMS
from nazarite.TGI.xz1.constants import (
    BASE_BODY,
    JOINT_NAMES,
    KIN_MJCF,
    MAX_LAG,
    NUM_J,
    XI_DIM,
)
from nazarite.TGI.xz1.mdp.mdp import unflatten_state

from .sgs import SuccessGuidedSampler


def _xyzw_to_wxyz(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., 3:4], q[..., :3]), dim=-1)


def _distance_success(
    walked: torch.Tensor,
    commanded_distance: torch.Tensor,
    command_speed: torch.Tensor,
    remaining_time: torch.Tensor,
    survived: torch.Tensor,
    terrain_half_length: float,
) -> torch.Tensor:
    expected_distance = commanded_distance + command_speed * remaining_time
    threshold = torch.minimum(
        0.8 * expected_distance,
        torch.full_like(expected_distance, terrain_half_length),
    )
    return torch.where(expected_distance >= 1.0, walked > threshold, survived)


class MJLocoSim:
    """Adapt an existing MJLab ``ManagerBasedRlEnv`` to TGI's simulator API.

    The environment is configured with ``auto_reset=False`` so this adapter can
    snapshot the terminal state and contact labels before resetting done envs,
    matching the transition semantics expected by the reference replay buffer.
    """

    def __init__(
        self,
        env,
        *,
        sgs_spawns: int = 4,
        sgs_dirs: int = 4,
        sgs_window: int = 16,
        sgs_neighbor: float = 0.25,
        sgs_target: float = 0.8,
    ) -> None:
        self.env = env.unwrapped
        self.cfg = self.env.cfg
        self.device = self.env.device
        self.N = self.env.num_envs
        self.dt = self.env.step_dt
        self.decimation = self.env.cfg.decimation
        self.episode_s = float(self.cfg.episode_length_s)
        self.robot = self.env.scene["robot"]
        self.contact = self.env.scene["feet_ground_contact"]
        self.terrain = self.env.scene.terrain
        self.terrain_generator = self.env.cfg.scene.terrain.terrain_generator
        self._root_body = self.robot.indexing.root_body_id

        self.kin_model = mujoco.MjModel.from_xml_path(KIN_MJCF)
        self.joint_names = list(JOINT_NAMES)
        mj_names = [
            self.kin_model.joint(i).name
            for i in range(self.kin_model.njnt)
            if self.kin_model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        if set(mj_names) != set(JOINT_NAMES):
            raise ValueError("TGI XZ1 joint names do not match the MJCF model")
        self.i_of_m = torch.tensor(
            [self.robot.joint_names.index(name) for name in mj_names],
            device=self.device,
        )
        action_term = self.env.action_manager.get_term("joint_pos")
        self.a_of_m = torch.tensor(
            [action_term.target_names.index(name) for name in mj_names],
            device=self.device,
        )
        self.joint_names = mj_names
        self.default_q = self.robot.data.default_joint_pos[0, self.i_of_m].clone()
        limits = self.robot.data.soft_joint_pos_limits[0, self.i_of_m]
        self.soft_limits = limits[:, 0].clone(), limits[:, 1].clone()
        scale = action_term.scale
        if isinstance(scale, torch.Tensor):
            self.action_scale = scale[0, self.a_of_m].clone()
        else:
            self.action_scale = torch.full((NUM_J,), float(scale), device=self.device)
        self.feet = self.contact.primary_names
        self._foot_ids = torch.tensor(
            [self.feet.index(name) for name in XZ1_FOOT_GEOMS], device=self.device
        )
        self.torso = self.robot.find_bodies(BASE_BODY, preserve_order=True)[0][0]

        self.a_prev = torch.zeros(self.N, NUM_J, device=self.device)
        self.estimator_history = torch.zeros(self.N, 4, 57, device=self.device)
        self._estimator_x = torch.zeros(self.N, 4, 57, device=self.device)
        self._estimator_y = torch.zeros(self.N, 3, device=self.device)
        self._estimator_initialized = torch.zeros(
            self.N, dtype=torch.bool, device=self.device
        )
        self.ep_ret = torch.zeros(self.N, device=self.device)
        self.ep_len = torch.zeros(self.N, device=self.device)
        self.cfg_id = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.cmd_dist = torch.zeros(self.N, device=self.device)
        self.start_xy = torch.zeros(self.N, 2, device=self.device)
        self.extra_termination: Callable[[tuple], torch.Tensor] | None = None
        self._actuator_lag: torch.Tensor | None = None
        self._snap = None
        self._init_terrain_sampling()
        self._terrain_names = list(self.terrain_generator.sub_terrains)
        self._init_sgs(sgs_spawns, sgs_dirs, sgs_window, sgs_neighbor, sgs_target)
        self.env._tgi_sim = self
        ids = torch.arange(self.N, device=self.device)
        self._sample_terrain_configs(ids)
        self.env.reset(env_ids=ids)
        self._initialize_actuator_lag()
        self._set_xi()
        self._set_sgs_heading(ids)
        self.start_xy[:] = self.robot.data.root_link_pose_w[:, :2]
        self._success_cmd = self.command()

    def _init_terrain_sampling(self) -> None:
        self.terrain_origins = self.terrain.terrain_origins
        if self.terrain_origins is None:
            raise ValueError("TGI requires a generated terrain grid")
        proportions = torch.tensor(
            [cfg.proportion for cfg in self.terrain_generator.sub_terrains.values()],
            device=self.device,
            dtype=torch.float32,
        )
        self.group_prior = proportions / proportions.sum()
        cols = self.terrain_origins.shape[1]
        self._col_type = torch.arange(cols, device=self.device)

    def _init_sgs(
        self, spawns: int, directions: int, window: int, neighbor: float, target: float
    ) -> None:
        n = math.isqrt(spawns)
        if spawns < 1 or n * n != spawns or directions < 1:
            raise ValueError(
                "SGS spawns must be a positive square and directions positive"
            )
        rows, cols = self.terrain_origins.shape[:2]
        configs_per_cell = spawns * directions
        config_ids = torch.arange(rows * cols * configs_per_cell, device=self.device)
        cell_cols = config_ids // configs_per_cell % cols
        previous = torch.where(
            config_ids >= cols * configs_per_cell,
            config_ids - cols * configs_per_cell,
            torch.full_like(config_ids, -1),
        )
        self.sgs_spawns, self.sgs_dirs = spawns, directions
        self._sgs = SuccessGuidedSampler(
            rows * cols * configs_per_cell,
            self.device,
            window=window,
            target=target,
            group=self._col_type[cell_cols],
            group_prior=self.group_prior,
            prev=previous,
            neighbor=neighbor,
        )
        pose_range = self.cfg.events["reset_base"].params["pose_range"]
        for axis in ("x", "y"):
            lo, hi = pose_range[axis]
            pose_range[axis] = (lo / n, hi / n)

    def _sample_terrain_configs(self, env_ids: torch.Tensor) -> None:
        cols = self.terrain_origins.shape[1]
        per_cell = self.sgs_spawns * self.sgs_dirs
        self.cfg_id[env_ids] = self._sgs.sample(len(env_ids))
        cells = self.cfg_id[env_ids] // per_cell
        levels, types = cells // cols, cells % cols
        self.terrain.terrain_levels[env_ids] = levels
        self.terrain.terrain_types[env_ids] = types
        origins = self.terrain_origins[levels, types].clone()
        spawn = (self.cfg_id[env_ids] % per_cell) // self.sgs_dirs
        n = math.isqrt(self.sgs_spawns)
        pose = self.cfg.events["reset_base"].params["pose_range"]
        span = torch.tensor(
            ((pose["x"][1] - pose["x"][0]) * n, (pose["y"][1] - pose["y"][0]) * n),
            device=self.device,
        )
        offset = torch.stack((spawn // n, spawn % n), dim=-1).float()
        origins[:, :2] += ((offset + 0.5) / n - 0.5) * span
        self.terrain.env_origins[env_ids] = origins

    def _success(self, env_ids: torch.Tensor) -> torch.Tensor:
        position = self.robot.data.root_link_pose_w[env_ids, :2]
        walked = (position - self.start_xy[env_ids]).norm(dim=-1)
        remaining = (self.episode_s - self.ep_len[env_ids] * self.dt).clamp(min=0.0)
        speed = self._success_cmd[env_ids, :2].norm(dim=-1)
        survived = self.ep_len[env_ids] >= self.episode_s / self.dt - 1
        return _distance_success(
            walked,
            self.cmd_dist[env_ids],
            speed,
            remaining,
            survived,
            self.terrain_generator.size[0] / 2,
        )

    def _set_xi(self) -> None:
        model = self.env.sim.model
        indexing = self.robot.indexing
        foot_ids = torch.tensor(
            [
                self.robot.indexing.geom_ids[self.robot.find_geoms(name)[0][0]]
                for name in XZ1_FOOT_GEOMS
            ],
            device=self.device,
        )
        com = model.body_ipos[:, self._root_body]
        default_com = self.env.sim.get_default_field("body_ipos")[self._root_body]
        body_mass = model.body_mass[:, self._root_body]
        default_mass = self.env.sim.get_default_field("body_mass")[self._root_body]
        dof_ids = indexing.joint_v_adr[self.i_of_m]
        default_armature = self.env.sim.get_default_field("dof_armature")[dof_ids]
        armature = model.dof_armature[:, dof_ids]
        friction = model.dof_frictionloss[:, dof_ids].mean(dim=-1)
        geom_friction = model.geom_friction[:, foot_ids, 0].mean(dim=-1)

        self._xi = torch.zeros(self.N, XI_DIM, device=self.device)
        self._xi[:, 0] = geom_friction
        self._xi[:, 1:4] = com - default_com
        self._xi[:, 4 : 4 + NUM_J] = self.robot.data.encoder_bias[:, self.i_of_m]
        self._xi[:, 4 + NUM_J] = friction
        self._xi[:, 6 + NUM_J] = (armature / default_armature).mean(dim=-1)
        self._xi[:, 8 + NUM_J] = body_mass - default_mass

        delay_groups = self.robot._builtin_group._delayed_groups
        if delay_groups:
            delay = delay_groups[0].delay_buffer
            if delay is None:
                raise RuntimeError("XZ1 actuator delay buffer is uninitialized")
            self._xi[:, 7 + NUM_J] = delay.current_lags.float()

    def _initialize_actuator_lag(self, env_ids: torch.Tensor | None = None) -> None:
        groups = self.robot._builtin_group._delayed_groups
        if not groups:
            raise RuntimeError("TGI requires a delayed XZ1 position actuator")
        if self._actuator_lag is None:
            self._actuator_lag = torch.randint(
                MAX_LAG + 1, (self.N,), device=self.device
            )
        lag = self._actuator_lag if env_ids is None else self._actuator_lag[env_ids]
        for group in groups:
            if group.delay_buffer is None:
                raise RuntimeError("XZ1 actuator delay buffer is uninitialized")
            group.delay_buffer.set_lags(lag, env_ids)

    def _set_sgs_heading(self, env_ids: torch.Tensor) -> None:
        """Align heading-command environments with their sampled SGS direction bin."""
        term = self.env.command_manager.get_term("twist")
        direction_bin = self.cfg_id[env_ids] % self.sgs_dirs
        heading = (direction_bin + torch.rand(len(env_ids), device=self.device)) * (
            2 * math.pi / self.sgs_dirs
        ) - math.pi
        velocity = term.vel_command_b[env_ids]
        target = heading - torch.atan2(velocity[:, 1], velocity[:, 0])
        term.heading_target[env_ids] = torch.atan2(torch.sin(target), torch.cos(target))

    def _flat_state(self) -> torch.Tensor:
        data = self.robot.data
        pose = data.root_link_pose_w
        velocity = data.root_link_vel_w
        return torch.cat(
            (
                pose[:, :3],
                _xyzw_to_wxyz(pose[:, 3:7]),
                velocity[:, :3],
                velocity[:, 3:6],
                data.joint_pos[:, self.i_of_m],
                data.joint_vel[:, self.i_of_m],
            ),
            dim=-1,
        ).clone()

    def flat_state(self) -> torch.Tensor:
        return self._flat_state()

    def state(self):
        return unflatten_state(self.flat_state())

    def command(self) -> torch.Tensor:
        """Body-frame velocity command (vx, vy, wz) from MJLab's command manager."""
        return self.env.command_manager.get_command("twist").clone()

    def xi(self) -> torch.Tensor:
        return self._xi

    def _read_estimator_frame(self) -> torch.Tensor:
        data = self.robot.data
        imu_acc = self.env.scene["robot/imu_acc"].data / 9.80665
        imu_gyro = self.env.scene["robot/imu_ang_vel"].data
        q = data.joint_pos_biased[:, self.i_of_m] - self.default_q
        qd = data.joint_vel[:, self.i_of_m]
        targets = data.joint_pos_target[:, self.i_of_m].clone()
        for group in self.robot._builtin_group._delayed_groups:
            if group.target_attr != "joint_pos_target":
                continue
            target_ids = group.target_ids.tolist()
            selected = [
                (index, target_ids.index(int(joint_id)))
                for index, joint_id in enumerate(self.i_of_m.tolist())
                if int(joint_id) in target_ids
            ]
            if selected:
                target_columns, delayed_columns = zip(*selected, strict=True)
                if group.delay_buffer is None or not group.delay_buffer.is_initialized:
                    raise RuntimeError("XZ1 actuator delay buffer is uninitialized")
                targets[:, list(target_columns)] = group.delay_buffer.peek()[
                    :, list(delayed_columns)
                ]
        targets = (targets - self.default_q) / self.action_scale
        frame = torch.cat(
            (
                imu_acc,
                imu_gyro,
                data.projected_gravity_b,
                torch.cos(q),
                torch.sin(q),
                qd,
                targets,
            ),
            dim=-1,
        )
        if frame.shape != (self.N, 57):
            raise RuntimeError(f"Expected estimator frames [N, 57], got {frame.shape}")
        return frame

    def estimator_window(self) -> torch.Tensor:
        frame = self._read_estimator_frame()
        reset = self.ep_len == 0
        shifted = torch.cat((self.estimator_history[:, 1:], frame[:, None, :]), dim=1)
        self.estimator_history = torch.where(
            reset[:, None, None], frame[:, None, :].expand(-1, 4, -1), shifted
        )
        self._estimator_initialized |= reset
        self._estimator_x = self.estimator_history.clone()
        self._estimator_y = self.robot.data.root_link_lin_vel_b.clone()
        return self._estimator_x

    def estimator_target(self) -> torch.Tensor:
        return self._estimator_y

    def foot_contact(self) -> torch.Tensor:
        found = self.contact.data.found
        if found is None:
            raise RuntimeError("TGI foot sensor must provide contact-found labels")
        return (found[:, self._foot_ids] > 0).float()

    def body_forces(self) -> torch.Tensor:
        history = self.contact.data.force_history
        if history is None:
            force = self.contact.data.force
            if force is None:
                raise RuntimeError("TGI foot sensor must provide contact forces")
            return force[:, self._foot_ids]
        return history[:, self._foot_ids].mean(dim=2)

    def heightmap(self, device: str, res: float = 0.04):
        from ..mdp.heightmap import HeightMap

        model, data = self.env.sim.mj_model, self.env.sim.mj_data
        origins = self.terrain_origins.detach().cpu().numpy()
        size_x, size_y = self.terrain_generator.size
        x0 = float(origins[..., 0].min() - size_x / 2)
        x1 = float(origins[..., 0].max() + size_x / 2)
        y0 = float(origins[..., 1].min() - size_y / 2)
        y1 = float(origins[..., 1].max() + size_y / 2)
        nx = int(np.ceil((x1 - x0) / res)) + 1
        ny = int(np.ceil((y1 - y0) / res)) + 1
        heights = np.full((nx, ny), -5.0, dtype=np.float32)
        direction = np.array((0.0, 0.0, -1.0), dtype=np.float64)
        start_z = max(10.0, float(model.stat.extent) * 2.0)
        groups = np.ones(6, dtype=np.uint8)
        geomid = np.array([-1], dtype=np.int32)
        for i in range(nx):
            for j in range(ny):
                point = np.array((x0 + i * res, y0 + j * res, start_z))
                distance = mujoco.mj_ray(
                    model,
                    data,
                    point,
                    direction,
                    groups,
                    True,
                    self._root_body,
                    geomid,
                )
                if distance >= 0:
                    heights[i, j] = start_z - distance
        return HeightMap(torch.from_numpy(heights).to(device), (x0, y0), res)

    def step(self, action: torch.Tensor) -> dict:
        state = self.flat_state()
        command = self.command()
        self._success_cmd.copy_(command)
        self.cmd_dist += command[:, :2].norm(dim=-1) * self.dt
        a_prev = self.a_prev.clone()
        self._snap = None
        actions = action[:, self.a_of_m]
        _, reward, terminated, truncated, extras = self.env.step(actions)
        state_next = self.flat_state()
        contacts = self.foot_contact()
        forces = self.body_forces()
        done = terminated | truncated
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids):
            self._snap = (state_next.clone(), contacts.clone(), forces.clone())
        out = {
            "s": state,
            "a": action.clone(),
            "a_prev": a_prev,
            "s1": state_next,
            "c1": contacts,
            "f1": forces,
            "cmd": command,
            "xi": self.xi().clone(),
            "estimator_x": self._estimator_x.clone(),
            "estimator_y": self._estimator_y.clone(),
            "r_sim": reward.clone(),
            "term": terminated.clone(),
            "done": done.clone(),
            "ep_step": self.ep_len.clone(),
        }
        self.ep_ret += reward
        self.ep_len += 1
        self.a_prev = action.clone()
        if len(ids):
            out["ep_len"] = self.ep_len[ids].clone()
            out["ep_ret"] = self.ep_ret[ids].clone()
            out["ep_level"] = self.terrain.terrain_levels[ids].clone()
            out["ep_type"] = self.terrain.terrain_types[ids].clone()
            out["ep_ids"] = ids
            out["episode_log"] = {
                key: value
                for key, value in extras.get("log", {}).items()
                if key.startswith(("Episode_Reward/", "Episode_Termination/"))
            }
            self._sgs.record(self.cfg_id[ids], self._success(ids))
            self._sample_terrain_configs(ids)
            self.env.reset(env_ids=ids)
            self._initialize_actuator_lag(ids)
            self._set_sgs_heading(ids)
            self.start_xy[ids] = self.robot.data.root_link_pose_w[ids, :2]
            self._success_cmd[ids] = self.command()[ids]
            self.cmd_dist[ids] = 0.0
            self.estimator_history[ids] = 0.0
            self._estimator_initialized[ids] = False
            self.ep_ret[ids] = 0.0
            self.ep_len[ids] = 0.0
            self.a_prev[ids] = 0.0
        return out

    def sgs_stats(self) -> dict[str, float]:
        return self._sgs.stats()

    def sgs_type_shares(self) -> dict[int, tuple[float, float, float]]:
        assert self._sgs.group is not None
        share = torch.zeros_like(self.group_prior).index_add_(
            0, self._sgs.group, self._sgs.probs()
        )
        solved = torch.zeros_like(self.group_prior).index_add_(
            0, self._sgs.group, (self._sgs.effective_success() >= 0.8).float()
        )
        count = torch.bincount(self._sgs.group, minlength=len(self.group_prior))
        return {
            index: (
                float(prior),
                float(share[index]),
                float(solved[index] / count[index].clamp(min=1)),
            )
            for index, prior in enumerate(self.group_prior)
        }

    def sgs_profile(self):
        rows, cols = self.terrain_origins.shape[:2]
        per_cell = self.sgs_spawns * self.sgs_dirs
        probs = self._sgs.probs().view(rows, cols, per_cell)
        success = self._sgs.success_rate().view(rows, cols, per_cell)
        count = self._sgs.count.view(rows, cols, per_cell).float()
        profile = {}
        for terrain_type in self._col_type.unique().tolist():
            mask = self._col_type == terrain_type
            share = probs[:, mask].sum((1, 2))
            profile[terrain_type] = (
                success[:, mask].mean((1, 2)),
                share / share.sum().clamp(min=1e-12),
                count[:, mask].mean((1, 2)),
            )
        return profile

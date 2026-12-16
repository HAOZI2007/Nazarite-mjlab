from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch

from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from nazarite.TGI.xz1.constants import JOINT_NAMES


class TGIVelocityEstimatorRecorder(RecorderTerm):
    def __init__(self, cfg: RecorderTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        output_dir = cfg.params.get("output_dir")
        if not output_dir:
            raise ValueError("TGI estimator recorder requires params.output_dir")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.control_dt = float(env.step_dt)
        self.joint_names = JOINT_NAMES

        self.joint_ids, _ = self.robot.find_joints(JOINT_NAMES, preserve_order=True)
        joint_ids = list(self.joint_ids)
        self._delayed_targets = []
        for group in self.robot._builtin_group._delayed_groups:
            if group.target_attr != "joint_pos_target":
                continue
            group_joint_ids = group.target_ids.tolist()
            selected = [
                (index, group_joint_ids.index(joint_id))
                for index, joint_id in enumerate(joint_ids)
                if joint_id in group_joint_ids
            ]
            if selected:
                target_ids, delayed_ids = zip(*selected, strict=True)
                self._delayed_targets.append(
                    (group, list(target_ids), list(delayed_ids))
                )
        self.history: list[deque[np.ndarray]] = [
            deque(maxlen=4) for _ in range(env.num_envs)
        ]
        self.history_t = [deque(maxlen=4) for _ in range(env.num_envs)]
        self.episode_x = [[] for _ in range(env.num_envs)]
        self.episode_y = [[] for _ in range(env.num_envs)]
        self.episode_t = [[] for _ in range(env.num_envs)]
        self.episode_index = [0 for _ in range(env.num_envs)]

    def record_post_reset(self, env_ids):
        for env_id in env_ids.tolist():
            self._flush_episode(env_id)
            self.history[env_id].clear()
            self.history_t[env_id].clear()

    def _read_applied_action(self) -> torch.Tensor:
        """Read position targets currently delivered after actuator delay."""
        robot_data = self.robot.data
        targets = robot_data.joint_pos_target[:, self.joint_ids].clone()

        # Builtin position actuators delay the target before writing ctrl.
        # `ctrl` itself contains actuator output, not the joint-position target.
        for group, target_ids, delayed_ids in self._delayed_targets:
            if group.delay_buffer is None or not group.delay_buffer.is_initialized:
                raise RuntimeError("XZ1 actuator delay buffer is not initialized")
            targets[:, target_ids] = group.delay_buffer.peek()[:, delayed_ids]

        return targets

    def _read_frames_and_targets(self) -> tuple[torch.Tensor, torch.Tensor]:
        robot_data = self.robot.data

        # IMU XML 传感器会自动加入 scene，不必先放进策略观测组。
        # 仿真原始加速度是 m/s^2；规范用 g 时需要转换。
        imu_acc = self._env.scene["robot/imu_acc"].data / 9.80665
        imu_gyro = self._env.scene["robot/imu_ang_vel"].data
        gravity = robot_data.projected_gravity_b

        q = (
            robot_data.joint_pos[:, self.joint_ids]
            - robot_data.default_joint_pos[:, self.joint_ids]
        )
        qd = robot_data.joint_vel[:, self.joint_ids]
        u_applied = self._read_applied_action()

        frame = torch.cat(
            [
                imu_acc,
                imu_gyro,
                gravity,
                torch.cos(q),
                torch.sin(q),
                qd,
                u_applied,
            ],
            dim=-1,
        )
        if frame.shape != (self._env.num_envs, 57):
            raise RuntimeError(
                f"Expected [{self._env.num_envs}, 57] frames, got {tuple(frame.shape)}"
            )

        # 直接取机体系 base 速度作为监督标签。
        target = robot_data.root_link_lin_vel_b
        return frame.detach(), target.detach()

    @torch.no_grad()
    def record_post_step(self):
        env = self._env
        done = env.reset_buf.bool().cpu().numpy()
        frames, targets = self._read_frames_and_targets()
        frames = frames.cpu().numpy()
        targets = targets.cpu().numpy()
        timestamps = env.episode_length_buf.cpu().numpy() * self.control_dt

        for env_id in range(env.num_envs):
            if done[env_id]:
                continue

            self.history[env_id].append(frames[env_id].copy())
            self.history_t[env_id].append(float(timestamps[env_id]))

            if len(self.history[env_id]) == 4:
                self.episode_x[env_id].append(np.stack(self.history[env_id]))
                self.episode_y[env_id].append(targets[env_id].copy())
                self.episode_t[env_id].append(tuple(self.history_t[env_id]))

    def _flush_episode(self, env_id: int) -> None:
        xs = self.episode_x[env_id]
        if not xs:
            return
        episode_id = self.episode_index[env_id]
        path = self.output_dir / f"episode_env{env_id:04d}_{episode_id:06d}.npz"
        while path.exists():
            episode_id += 1
            path = self.output_dir / f"episode_env{env_id:04d}_{episode_id:06d}.npz"
        np.savez_compressed(
            path,
            x=np.asarray(xs, dtype=np.float32),
            target_v_base=np.asarray(self.episode_y[env_id], dtype=np.float32),
            timestamps=np.asarray(self.episode_t[env_id], dtype=np.float64),
            episode_id=np.asarray(episode_id, dtype=np.int64),
            env_id=np.asarray(env_id, dtype=np.int64),
            control_dt=np.asarray(self.control_dt, dtype=np.float32),
            joint_names=np.asarray(self.joint_names),
            input_layout=np.asarray(
                "imu_acc_g,imu_gyro,projected_gravity,cos_q,sin_q,qd,u_applied"
            ),
            target_frame=np.asarray("base_link"),
        )
        self.episode_index[env_id] = episode_id + 1
        xs.clear()
        self.episode_y[env_id].clear()
        self.episode_t[env_id].clear()

    def close(self) -> None:
        for env_id in range(self._env.num_envs):
            self._flush_episode(env_id)

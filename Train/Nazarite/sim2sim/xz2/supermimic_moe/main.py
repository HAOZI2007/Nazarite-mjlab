"""Run XZ2 SuperMimic-MoE in the Robocon2027 MuJoCo arena."""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from sim2sim.shared.camera import FollowCameraConfig, follow_robot
from sim2sim.shared.config import ROOT
from sim2sim.shared.gamepad import GamepadController, format_gamepads, list_gamepads
from sim2sim.shared.keyboard import KeyboardController
from sim2sim.shared.mujoco_io import MuJoCoIO
from sim2sim.shared.observation import build_actor_terms
from sim2sim.xz2.him.main import CONTROL_DT, JOINT_NAMES, SCENE, XZ2IO
from sim2sim.xz2.supermimic_moe.policy import (
    FRAME_DIM,
    LEGACY_FRAME_DIM,
    SuperMimicMoEPolicy,
)

DEFAULT_POLICY = ROOT / "sim2sim/xz2/supermimic-moe/policy.onnx"


class SuperMimicXZ2IO(XZ2IO):
    """Use the exported nominal gains and the same substep cap as training."""

    velocity_limit: float | None = None

    def configure_policy(self, policy: SuperMimicMoEPolicy) -> None:
        self.model.opt.solver = mujoco.mjtSolver.mjSOL_CG
        self.model.opt.ccd_iterations = 50
        self.action_scale[:] = policy.action_scales
        self.velocity_limit = policy.velocity_limit
        if policy.joint_gains is not None:
            kp, kd = policy.joint_gains
            self.model.actuator_gainprm[self.ctrl_ids, 0] = kp
            self.model.actuator_biasprm[self.ctrl_ids, 1] = -kp
            self.model.actuator_biasprm[self.ctrl_ids, 2] = -kd
        if policy.actuator_limits is not None:
            armature, effort = policy.actuator_limits
            self.model.dof_armature[self.qvel_ids] = armature
            self.model.actuator_forcerange[self.ctrl_ids] = np.column_stack(
                (-effort, effort)
            )
            # Refresh inertia-dependent constants before restoring the spawn state.
            mujoco.mj_setConst(self.model, self.data)
        self.reset()

    def step(self) -> None:
        limit = self.velocity_limit
        if limit is None:
            return super().step()
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
            speed = self.data.qvel[self.qvel_ids]
            limited = np.clip(speed, -limit, limit)
            self.data.qpos[self.qpos_ids] += self.model.opt.timestep * (limited - speed)
            self.data.qvel[self.qvel_ids] = limited


def build_observation(
    io: MuJoCoIO,
    command: np.ndarray,
    last_action: np.ndarray,
    *,
    episode_step: int = 0,
    period: float | None = 0.6,
    threshold: float = 0.1,
) -> np.ndarray:
    """Build the reference frame or use the scaled legacy layout for old ONNX files."""
    terms = build_actor_terms(io, command, last_action)
    if period is None:
        parts = (
            terms["base_ang_vel"] * 0.25,
            terms["projected_gravity"],
            terms["command"] * np.array([0.5, 1.0, 1.0], dtype=np.float32),
            terms["joint_pos"],
            terms["joint_vel"] * 0.05,
            terms["actions"],
        )
        width = LEGACY_FRAME_DIM
    else:
        phase = np.zeros(2, dtype=np.float32)
        cmd = terms["command"]
        if np.linalg.norm(cmd[:2]) + abs(cmd[2]) > threshold:
            cycle_steps = period / CONTROL_DT
            angle = 2 * np.pi * ((episode_step % cycle_steps) / cycle_steps)
            phase[:] = (np.sin(angle), np.cos(angle))
        parts = (
            terms["base_ang_vel"],
            terms["projected_gravity"],
            terms["joint_pos"],
            terms["joint_vel"],
            terms["actions"],
            cmd,
            phase,
        )
        width = FRAME_DIM
    frame = np.concatenate(parts).astype(np.float32)
    if frame.shape != (width,) or not np.isfinite(frame).all():
        raise FloatingPointError("SuperMimic observation frame is invalid")
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--gamepad", action="store_true")
    parser.add_argument("--list-gamepads", action="store_true")
    parser.add_argument("--gamepad-device")
    parser.add_argument("--max-vx", type=float, default=1.0)
    parser.add_argument("--max-vy", type=float, default=1.0)
    parser.add_argument("--max-yaw", type=float, default=1.0)
    parser.add_argument("--deadzone", type=float, default=0.08)
    parser.add_argument("--axis-vx", default="ABS_Y")
    parser.add_argument("--axis-vy", default="ABS_X")
    parser.add_argument("--axis-yaw", default="ABS_RX")
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    parser.add_argument("--spawn", type=float, nargs=3, default=(0.0, 0.0, 0.306))
    parser.add_argument("--spawn-yaw", type=float, default=0.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--no-camera-follow", action="store_true")
    args = parser.parse_args()
    if args.duration < 0 or (args.headless and args.duration <= 0):
        parser.error("--headless requires --duration > 0")
    return args


def main() -> None:
    args = parse_args()
    if args.list_gamepads:
        devices = list_gamepads()
        print(
            format_gamepads(devices) if devices else "No compatible gamepad detected."
        )
        return
    io = SuperMimicXZ2IO(args.scene, args.spawn, args.spawn_yaw)
    policy = SuperMimicMoEPolicy(args.policy, joint_names=JOINT_NAMES)
    io.configure_policy(policy)
    gamepad = None
    keyboard = None
    viewer = None
    viewer_threads: set[threading.Thread] = set()
    reset_requested = False

    def on_key(key: int) -> None:
        nonlocal reset_requested
        if key == ord("R"):
            reset_requested = True

    print(f"[XZ2 SuperMimic-MoE] policy: {args.policy}")
    print(f"[XZ2 SuperMimic-MoE] scene: {args.scene}")
    print(
        f"[XZ2 SuperMimic-MoE] 5x{policy.frame_dim} history, 50 Hz control / 200 Hz physics"
    )
    try:
        if args.gamepad and not args.headless:
            try:
                gamepad = GamepadController(
                    args.gamepad_device,
                    max_vx=args.max_vx,
                    max_vy=args.max_vy,
                    max_yaw=args.max_yaw,
                    deadzone=args.deadzone,
                    axis_vx=args.axis_vx,
                    axis_vy=args.axis_vy,
                    axis_yaw=args.axis_yaw,
                )
            except RuntimeError as error:
                if args.gamepad_device or "No gamepad found" not in str(error):
                    raise
                keyboard = KeyboardController()
                print("[XZ2 SuperMimic-MoE] no gamepad; keyboard control enabled")
            if gamepad is not None:
                print(f"[XZ2 SuperMimic-MoE] gamepad: {gamepad.name} ({gamepad.path})")
                print(f"[XZ2 SuperMimic-MoE] {gamepad.axis_mapping}")
        if not args.headless:
            previous_threads = set(threading.enumerate())
            viewer = mujoco.viewer.launch_passive(
                io.model, io.data, key_callback=on_key
            )
            viewer_threads = set(threading.enumerate()) - previous_threads
        if keyboard is not None:
            print(
                "[XZ2 SuperMimic-MoE] W/S forward; A/D lateral; arrow keys yaw; R resets"
            )
        elif gamepad is not None:
            print(
                "[XZ2 SuperMimic-MoE] left stick vx/vy; right X yaw; Start / R resets"
            )
        camera = FollowCameraConfig()
        deadline = time.perf_counter()
        steps = 0
        while viewer is None or viewer.is_running():
            command = (
                gamepad.poll()
                if gamepad is not None
                else keyboard.poll(
                    max_vx=args.max_vx, max_vy=args.max_vy, max_yaw=args.max_yaw
                )
                if keyboard is not None
                else np.array([args.vx, args.vy, args.yaw], dtype=np.float32)
            )
            if reset_requested or (
                gamepad is not None and gamepad.consume_button("BTN_START")
            ):
                io.reset()
                policy.reset()
                reset_requested = False
            command = np.clip(command, -1.0, 1.0).astype(np.float32)
            frame = build_observation(
                io,
                command,
                policy.last_action,
                episode_step=policy.episode_step,
                period=policy.period,
                threshold=policy.threshold,
            )
            action = policy.step(frame)
            io.send_target(io.action_offset + io.action_scale * action)
            io.step()
            if not np.isfinite(io.data.qpos).all():
                raise FloatingPointError("Non-finite XZ2 simulation state")
            steps += 1
            if viewer is not None:
                if not args.no_camera_follow:
                    follow_robot(viewer, io.data.qpos[:3], camera)
                viewer.sync()
            if args.duration and steps * CONTROL_DT >= args.duration:
                break
            if viewer is not None:
                deadline += CONTROL_DT
                time.sleep(max(0.0, deadline - time.perf_counter()))
                deadline = max(deadline, time.perf_counter() - CONTROL_DT)
        print(
            f"[XZ2 SuperMimic-MoE] simulated {steps * CONTROL_DT:.2f}s; base={io.data.qpos[:3]}"
        )
    finally:
        if viewer is not None:
            viewer.close()
            for thread in viewer_threads:
                thread.join(timeout=5.0)
        if gamepad is not None:
            gamepad.close()
        if keyboard is not None:
            keyboard.close()


if __name__ == "__main__":
    main()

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
from sim2sim.xz2.him.main import JOINT_NAMES, XZ2IO
from sim2sim.xz2.supermimic_moe.policy import SuperMimicMoEPolicy

DEFAULT_POLICY = ROOT / "sim2sim/xz2/supermimic-moe/policy.onnx"
SCENE = ROOT / "sim2sim/assets/Robocon2027.xml"
DEFAULT_Q = np.array(
    [
        0.0, 0.97798, -1.84901,
        0.0, 0.97798, -1.83671,
        0.0, 0.97798, -1.84941,
        0.0, 0.97798, -1.84096,
    ], dtype=np.float32,
)
STANCE_PRECOMP = np.array(
    [
        -0.087352, 0.005355, 0.188226,
        0.079653, 0.002688, 0.172617,
        0.078949, 0.006271, 0.175870,
        -0.085212, 0.003527, 0.185149,
    ],
    dtype=np.float32,
)
ACTION_SCALE = np.full(12, 0.25, dtype=np.float32)
FOOT_GEOM_NAMES = tuple(
    f"{leg}_foot_link_collision" for leg in ("FL", "FR", "RR", "RL")
)
FOOT_SLIDE_FRICTION = 0.8
PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION


class SuperMimicXZ2IO(XZ2IO):
    """Apply this run's stance, actuator and observation conventions."""

    def __init__(self, scene: Path, spawn: tuple[float, ...], yaw: float) -> None:
        super().__init__(scene, spawn, yaw)
        foot_geom_ids = [self.model.geom(name).id for name in FOOT_GEOM_NAMES]
        self.model.geom_friction[foot_geom_ids, 0] = FOOT_SLIDE_FRICTION
        self.model.actuator_gainprm[:, 0] = 35.5
        self.model.actuator_biasprm[:, 1] = -35.5
        self.model.actuator_biasprm[:, 2] = -1.8
        self.default_q = DEFAULT_Q.copy()
        self.action_offset = DEFAULT_Q + STANCE_PRECOMP
        self.action_scale = ACTION_SCALE.copy()
        self.control_dt = CONTROL_DT
        self.decimation = DECIMATION
        self.reset()


def build_observation(
    io: MuJoCoIO, command: np.ndarray, last_action: np.ndarray
) -> np.ndarray:
    """Build one frame using the exact 45D SuperMimic training order/scales."""
    terms = build_actor_terms(io, command, last_action)
    frame = np.concatenate(
        (
            terms["base_ang_vel"] * 0.25,
            terms["projected_gravity"],
            terms["command"] * np.array([0.5, 1.0, 1.0], dtype=np.float32),
            terms["joint_pos"],
            terms["joint_vel"] * 0.05,
            terms["actions"],
        )
    ).astype(np.float32)
    if frame.shape != (45,) or not np.isfinite(frame).all():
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
    print("[XZ2 SuperMimic-MoE] 5x45 history, 50 Hz control / 200 Hz physics")
    try:
        if args.gamepad:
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
            frame = build_observation(io, command, policy.last_action)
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

"""Run the trained XZ2 HIM policy in the Robocon2027 MuJoCo arena."""

from __future__ import annotations

import argparse
import math
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from sim2sim.shared.camera import FollowCameraConfig, follow_robot
from sim2sim.shared.config import ROOT
from sim2sim.shared.gamepad import GamepadController, format_gamepads, list_gamepads
from sim2sim.shared.him.observation import HIMObservationBuilder
from sim2sim.shared.him.policy import HIMPolicy
from sim2sim.shared.keyboard import KeyboardController
from sim2sim.shared.mujoco_io import MuJoCoIO

RUN = ROOT / "logs/rsl_rl/xz2_him_complex/2026-12-17_18-51-21"
DEFAULT_POLICY = RUN / "model_86000.pt"
SCENE = ROOT / "sim2sim/assets/Robocon2027.xml"
ROBOT = ROOT / "MJCF-Manager/Robots/XZ2/xmls/xz2.xml"
JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in ("FL", "FR", "RR", "RL")
    for joint in ("hip", "thigh", "shank")
]
DEFAULT_Q = np.array(
    [
        0.0,
        0.97798,
        -1.84901,
        0.0,
        0.97798,
        -1.83671,
        0.0,
        0.97798,
        -1.84941,
        0.0,
        0.97798,
        -1.84096,
    ],
    dtype=np.float32,
)
ACTION_SCALE = np.full(12, 0.25, dtype=np.float32)
PHYSICS_DT = 0.005
DECIMATION = 4
CONTROL_DT = PHYSICS_DT * DECIMATION


class XZ2IO(MuJoCoIO):
    """Build XZ2 with the trained actuators and an external arena MJCF."""

    def __init__(self, scene: Path, spawn: tuple[float, ...], yaw: float) -> None:
        if not ROBOT.is_file():
            raise FileNotFoundError(f"XZ2 XML not found: {ROBOT}")
        spec = mujoco.MjSpec.from_file(str(scene.expanduser().resolve()))
        robot = mujoco.MjSpec.from_file(str(ROBOT))
        for actuator in list(robot.actuators):
            robot.delete(actuator)
        for name in JOINT_NAMES:
            joint = robot.joint(name)
            joint.armature = 0.025392063
            shank = "shank" in name
            kp = 35.5 if shank else 32.5
            actuator = robot.add_actuator(name=f"{name}_position", target=name)
            actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
            actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            actuator.gainprm[0] = kp
            actuator.biasprm[1] = -kp
            actuator.biasprm[2] = -1.8 if shank else -1.9
            actuator.forcelimited = True
            actuator.forcerange[:] = [-31.7, 31.7]
        spec.attach(robot, prefix="", frame=spec.worldbody.add_frame())
        spec.option.timestep = PHYSICS_DT
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        spec.option.iterations = 10
        spec.option.ls_iterations = 20
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.default_q = DEFAULT_Q.copy()
        self.action_offset = self.default_q.copy()
        self.action_scale = ACTION_SCALE.copy()
        self.control_dt = CONTROL_DT
        self.decimation = DECIMATION
        joint_ids = np.array([self.model.joint(name).id for name in JOINT_NAMES])
        # Match the encoder target bounds used in training and hardware deployment.
        self.lower, self.upper = np.round(self.model.jnt_range[joint_ids], 6).T
        self.qpos_ids = self.model.jnt_qposadr[joint_ids].copy()
        self.qvel_ids = self.model.jnt_dofadr[joint_ids].copy()
        self.ctrl_ids = np.array(
            [self.model.actuator(f"{name}_position").id for name in JOINT_NAMES]
        )
        self.sensor_ids = {"imu_ang_vel": self.model.sensor("imu_ang_vel").id}
        self.spawn = np.asarray(spawn, dtype=np.float64)
        radians = math.radians(yaw)
        self.quat = np.array([math.cos(radians / 2), 0.0, 0.0, math.sin(radians / 2)])
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = self.spawn
        self.data.qpos[3:7] = self.quat
        self.data.qpos[self.qpos_ids] = self.default_q
        self.data.ctrl[self.ctrl_ids] = self.action_offset
        mujoco.mj_forward(self.model, self.data)

    def get_joint_pos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_ids].copy()

    def get_joint_vel(self) -> np.ndarray:
        return self.data.qvel[self.qvel_ids].copy()

    def get_sensor(self, name: str) -> np.ndarray:
        sensor_id = self.sensor_ids[name]
        start = int(self.model.sensor_adr[sensor_id])
        size = int(self.model.sensor_dim[sensor_id])
        return self.data.sensordata[start : start + size].copy()

    def send_target(self, target_q: np.ndarray) -> None:
        target_q = np.asarray(target_q, dtype=np.float32)
        if target_q.shape != (12,):
            raise ValueError(f"Expected 12 joint targets, got {target_q.shape}")
        if not np.isfinite(target_q).all():
            raise FloatingPointError("Nonfinite XZ2 joint target")
        self.data.ctrl[self.ctrl_ids] = np.clip(target_q, self.lower, self.upper)

    def step(self) -> None:
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)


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
    io = XZ2IO(args.scene, args.spawn, args.spawn_yaw)
    if args.policy.resolve() == DEFAULT_POLICY.resolve():
        print("[XZ2 HIM] Bundled checkpoint predates default-angle targets. "
              "Use --policy with a newly trained model for validation.")
    policy = HIMPolicy(args.policy, joint_names=JOINT_NAMES)
    builder = HIMObservationBuilder()
    gamepad = None
    keyboard = None
    viewer = None
    viewer_threads: set[threading.Thread] = set()
    reset_requested = False

    def on_key(key: int) -> None:
        nonlocal reset_requested
        if key == ord("R"):
            reset_requested = True

    print(f"[XZ2 HIM] policy: {args.policy}")
    print(f"[XZ2 HIM] scene: {args.scene}")
    print(
        f"[XZ2 HIM] 282 observations (47 x 6), FL/FR/RR/RL, "
        f"50 Hz control / {1 / PHYSICS_DT:g} Hz physics"
    )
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
                print("[XZ2 HIM] no gamepad; keyboard control enabled")
            if gamepad is not None:
                print(f"[XZ2 HIM] gamepad: {gamepad.name} ({gamepad.path})")
                print(f"[XZ2 HIM] {gamepad.axis_mapping}")
        if not args.headless:
            previous_threads = set(threading.enumerate())
            viewer = mujoco.viewer.launch_passive(
                io.model, io.data, key_callback=on_key
            )
            viewer_threads = set(threading.enumerate()) - previous_threads
        controls = (
            "W/S forward; A/D lateral; arrow keys yaw; R resets history"
            if keyboard is not None
            else "left stick vx/vy; right X yaw; Start / R resets history"
        )
        print(f"[XZ2 HIM] {controls}")
        camera = FollowCameraConfig()
        deadline = time.perf_counter()
        steps = 0
        while viewer is None or viewer.is_running():
            command = (
                gamepad.poll()
                if gamepad is not None
                else keyboard.poll(
                    max_vx=args.max_vx,
                    max_vy=args.max_vy,
                    max_yaw=args.max_yaw,
                )
                if keyboard is not None
                else np.array([args.vx, args.vy, args.yaw], dtype=np.float32)
            )
            if reset_requested or (
                gamepad is not None and gamepad.consume_button("BTN_START")
            ):
                io.reset()
                builder.reset()
                policy.reset()
                reset_requested = False
            command = np.clip(command, -1.0, 1.0)
            obs = builder.build(io, command, policy.last_action)
            action = policy.step(obs)
            io.send_target(io.action_offset + io.action_scale * action)
            io.step()
            builder.advance(CONTROL_DT)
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
        print(f"[XZ2 HIM] simulated {steps * CONTROL_DT:.2f}s; base={io.data.qpos[:3]}")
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

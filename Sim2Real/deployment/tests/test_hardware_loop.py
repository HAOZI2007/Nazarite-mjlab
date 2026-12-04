"""Exercise the executable with four motor PTYs, an IMU PTY and operator PTY.

Only standard-library modules are used. No real device files are opened.
The tiny ONNX fixture is a constant policy: this verifies wiring and lifecycle,
not the stability of a learned policy on synthetic robot dynamics.
"""

import contextlib
import csv
import math
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest


BINARY = str(Path(sys.argv.pop(1)).resolve())
STANCE = [-0.066957, 0.880752, -1.692538, 0.060081, 0.875472, -1.697925,
          0.098188, 0.893905, -1.629242, -0.105410, 0.894866, -1.609567]
GEAR = 38 / 3


def varint(value):
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def field(index, value):
    if isinstance(value, int):
        return varint(index << 3) + varint(value)
    if isinstance(value, str):
        value = value.encode()
    return varint((index << 3) | 2) + varint(len(value)) + value


def constant_policy(path):
    # ONNX protobuf: declared 282-vector input, constant 12-vector output.
    def value_info(name, width):
        shape = field(1, field(1, 1)) + field(1, field(1, width))
        tensor_type = field(1, 1) + field(2, shape)
        return field(1, name) + field(2, field(1, tensor_type))

    tensor = field(1, 1) + field(1, 12) + field(2, 1) + field(9, bytes(48))
    attribute = field(1, "value") + field(5, tensor) + field(20, 4)
    node = field(2, "actions") + field(4, "Constant") + field(5, attribute)
    graph = (field(1, node) + field(2, "wiring_test") +
             field(11, value_info("observation", 282)) +
             field(12, value_info("actions", 12)))
    model = field(1, 8) + field(7, graph) + field(8, field(2, 13))
    metadata = {
        "him_version": "1", "him_frame_size": "47", "him_history_size": "6",
        "him_export_history_order": "frame_major_current_first",
        "him_last_action": "clipped_policy_action_before_joint_scale_and_offset",
        "joint_names": ",".join(f"{leg}_{joint}_joint"
                                for leg in ("FL", "FR", "RR", "RL")
                                for joint in ("hip", "thigh", "shank")),
        "observation_names": "base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,actions",
        "action_scale": ",".join(["0.25"] * 12),
        "joint_stiffness": ",".join(["32", "32", "35"] * 4),
        "joint_damping": ",".join(["1.9", "1.9", "1.8"] * 4),
        "default_joint_pos": ",".join([
            "0", "0.83", "-1.8702673", "0", "0.83", "-1.8604886",
            "0", "0.83", "-1.8705986", "0", "0.83", "-1.8635421",
        ]),
    }
    for key, value in metadata.items():
        model += field(14, field(1, key) + field(2, value))
    path.write_bytes(model)


def crc_words(data):
    crc = 0xFFFFFFFF
    for offset in range(0, len(data), 4):
        word = int.from_bytes(data[offset:offset + 4], "little")
        for bit in range(31, -1, -1):
            top = crc & 0x80000000
            crc = (crc << 1) & 0xFFFFFFFF
            if top:
                crc ^= 0x04C11DB7
            if word & (1 << bit):
                crc ^= 0x04C11DB7
    return crc


def imu_frame(kind, values):
    data = bytearray(bytes((0x55, 0xAA, 1, kind)) + struct.pack("<" + "f" * len(values), *values))
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ (0x1021 if crc & 0x8000 else 0)) & 0xFFFF
    return data + struct.pack("<H", crc) + b"\x0a"


class Uart:
    def __init__(self, leg=None):
        self.master, self.slave = pty.openpty()
        self.device = os.ttyname(self.slave)
        self.leg = leg
        self.closed = threading.Event()
        self.paused = threading.Event()
        self.gyro_paused = threading.Event()
        self.records = []
        self.errors = []
        self.positions = {i: round(1 * GEAR * 32768 / (2 * math.pi))
                          for i in range((leg or 0) * 3, (leg or 0) * 3 + 3)}
        self.thread = threading.Thread(target=self.serve, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.thread.join(timeout=1)
        os.close(self.master)
        os.close(self.slave)

    def serve(self):
        buffer = bytearray()
        try:
            while not self.closed.is_set():
                if self.leg is None:
                    if not self.paused.is_set():
                        gyro = b"" if self.gyro_paused.is_set() else imu_frame(2, [0, 0, 0])
                        os.write(self.master, gyro + imu_frame(4, [1, 0, 0, 0]))
                    self.closed.wait(0.005)
                    continue
                ready, _, _ = select.select([self.master], [], [], 0.01)
                if not ready:
                    continue
                buffer.extend(os.read(self.master, 4096))
                while len(buffer) >= 20:
                    frame = bytes(buffer[:20])
                    del buffer[:20]
                    if frame[:2] != b"\xfe\xee" or crc_words(frame[:16]) != struct.unpack_from("<I", frame, 16)[0]:
                        raise AssertionError("invalid motor command")
                    motor_id = frame[2] & 15
                    enabled = bool(frame[2] & 0x10)
                    if motor_id not in self.positions:
                        raise AssertionError("motor ID sent to the wrong leg")
                    if enabled and not frame[2] & 0x80:
                        raise AssertionError("missing motor timeout protection")
                    self.records.append((motor_id, enabled, struct.unpack_from("<i", frame, 8)[0]))
                    if enabled:
                        self.positions[motor_id] = struct.unpack_from("<i", frame, 8)[0]
                    if self.paused.is_set():
                        continue
                    reply = bytearray(26)
                    reply[:2] = b"\xfc\xee"
                    reply[2] = motor_id | (0x10 if enabled else 0)
                    reply[3:6] = bytes((25, 25, 48))
                    struct.pack_into("<i", reply, 10, self.positions[motor_id])
                    struct.pack_into("<I", reply, 22, crc_words(reply[2:22]))
                    os.write(self.master, reply)
        except BaseException as error:
            self.errors.append(error)


class HardwareLoopTest(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.motors = [self.stack.enter_context(Uart(leg)) for leg in range(4)]
        self.imu = self.stack.enter_context(Uart())
        self.log = self.directory / "control.csv"
        self.model = self.directory / "policy.onnx"
        constant_policy(self.model)
        calibration = self.directory / "motors.txt"
        with calibration.open("w") as output:
            output.write("# format_version: 2\n")
            for i, angle in enumerate(STANCE):
                direction = -1 if i % 2 else 1
                bias = angle - direction
                values = [1, angle, bias, math.degrees(1), math.degrees(angle), math.degrees(bias)]
                output.write(f"{i} {direction} " + " ".join(f"{v:.9f}" for v in values) + " frozen\n")
        self.config = self.directory / "run.conf"
        self.config.write_text(
            f"model = {self.model}\ncalibration = {calibration}\nlog = {self.log}\n" +
            "".join(f"motor.port{i} = {uart.device}\n" for i, uart in enumerate(self.motors)) +
            f"imu.device = {self.imu.device}\n"
            "motor.response_timeout_ms = 10\nstand.gain_seconds = 0.12\n"
            "stand.expected_pose = " + ",".join(str(q) for q in STANCE) + "\n" +
            "stand.min_seconds = 0.12\nstand.settle_seconds = 0.12\n"
            "policy.blend_seconds = 0.12\n"
        )
        self.process = None
        self.addCleanup(self.cleanup_process)

    def cleanup_process(self):
        if self.process and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.communicate()

    def rows(self):
        if not self.log.exists():
            return []
        with self.log.open() as source:
            return list(csv.DictReader(source))

    def wait_stage(self, name):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if any(row["stage"] == name for row in self.rows()):
                return
            if self.process.poll() is not None:
                self.fail(self.process.communicate()[0])
            time.sleep(0.01)
        self.fail(f"did not reach {name}")

    def start(self, mode):
        master, slave = pty.openpty()
        self.stack.callback(os.close, master)
        self.stack.callback(os.close, slave)
        self.keyboard = master
        self.process = subprocess.Popen(
            [BINARY, mode, "--config", str(self.config)], stdin=slave,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.wait_stage("policy" if mode == "--dry-run" else "waiting")

    def assert_stopped(self):
        for uart in self.motors:
            self.assertFalse(uart.errors, uart.errors)
            self.assertGreater(len(uart.records), 0)
            for motor_id in uart.positions:
                self.assertFalse([enabled for i, enabled, _ in uart.records if i == motor_id][-1])

    def test_real_io_enable_and_stop(self):
        self.start("--run")
        self.assertFalse(any(enabled for uart in self.motors for _, enabled, _ in uart.records))
        os.write(self.keyboard, b"1")
        self.wait_stage("ready")
        os.write(self.keyboard, b"2")
        self.wait_stage("policy")
        os.write(self.keyboard, b"q")
        output, _ = self.process.communicate(timeout=3)
        self.assertEqual(self.process.returncode, 0, output)
        self.assert_stopped()
        self.assertTrue(all(any(enabled for _, enabled, _ in u.records) for u in self.motors))
        for row in self.rows():
            self.assertAlmostEqual(float(row["gravity_z"]), -1, delta=1e-6)
            for i in range(12):
                self.assertAlmostEqual(float(row[f"q{i}"]), STANCE[i], delta=0.0001)

    def test_dry_run_never_enables(self):
        self.start("--dry-run")
        os.write(self.keyboard, b"12")
        time.sleep(0.15)
        self.process.send_signal(signal.SIGINT)
        output, _ = self.process.communicate(timeout=3)
        self.assertEqual(self.process.returncode, 0, output)
        self.assert_stopped()
        self.assertFalse(any(enabled for u in self.motors for _, enabled, _ in u.records))

    def test_imu_loss_stops_all_legs(self):
        self.start("--run")
        os.write(self.keyboard, b"1")
        self.wait_stage("ready")
        self.imu.paused.set()
        output, _ = self.process.communicate(timeout=3)
        self.assertNotEqual(self.process.returncode, 0, output)
        self.assertRegex(output, "fresh|IMU")
        self.assert_stopped()

    def test_uart_loss_stops_other_legs(self):
        self.start("--run")
        os.write(self.keyboard, b"1")
        self.wait_stage("ready")
        self.motors[1].paused.set()
        output, _ = self.process.communicate(timeout=3)
        self.assertNotEqual(self.process.returncode, 0, output)
        self.assert_stopped()

    def test_new_quaternions_do_not_hide_stale_gyro(self):
        self.start("--run")
        os.write(self.keyboard, b"1")
        self.wait_stage("ready")
        self.imu.gyro_paused.set()
        output, _ = self.process.communicate(timeout=3)
        self.assertNotEqual(self.process.returncode, 0, output)
        self.assertRegex(output, "fresh|IMU")
        self.assert_stopped()


if __name__ == "__main__":
    unittest.main()

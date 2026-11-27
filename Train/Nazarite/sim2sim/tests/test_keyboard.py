"""Tests for keyboard command mapping."""

import threading

import numpy as np

from sim2sim.shared.keyboard import KeyboardController, command_from_pressed


def test_wasd_and_arrows_map_to_velocity_axes():
    pressed = {"w", "a", "left"}
    command = command_from_pressed(pressed, max_vx=0.5, max_vy=0.3, max_yaw=0.4)
    np.testing.assert_allclose(command, [0.5, 0.3, 0.4])


def test_released_keys_produce_zero_command():
    command = command_from_pressed(set(), max_vx=1.0, max_vy=1.0, max_yaw=1.0)
    np.testing.assert_array_equal(command, [0.0, 0.0, 0.0])


def test_keyboard_controller_stops_motion_when_key_is_released():
    controller = KeyboardController.__new__(KeyboardController)
    controller._pressed = set()
    controller._lock = threading.Lock()
    controller._on_press("w")
    np.testing.assert_array_equal(
        controller.poll(max_vx=0.5, max_vy=0.3, max_yaw=0.4),
        [0.5, 0.0, 0.0],
    )
    controller._on_release("w")
    np.testing.assert_array_equal(
        controller.poll(max_vx=0.5, max_vy=0.3, max_yaw=0.4),
        [0.0, 0.0, 0.0],
    )

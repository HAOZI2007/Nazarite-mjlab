"""Global keyboard input for keyboard-controlled MuJoCo runs."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pynput import keyboard


def command_from_pressed(
    pressed: set[str], max_vx: float, max_vy: float, max_yaw: float
) -> np.ndarray:
    """Map WASD to translation and the arrow keys to yaw."""
    vx = float("w" in pressed) - float("s" in pressed)
    vy = float("a" in pressed) - float("d" in pressed)
    yaw = float("left" in pressed) - float("right" in pressed)
    return np.asarray([vx * max_vx, vy * max_vy, yaw * max_yaw], dtype=np.float32)


class KeyboardController:
    """Track held keys with pynput and return normalized motion commands."""

    def __init__(self) -> None:
        from pynput import keyboard as pynput_keyboard

        self._pressed: set[str] = set()
        self._lock = threading.Lock()
        self._listener = pynput_keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.start()

    @staticmethod
    def _key_name(key: keyboard.Key | keyboard.KeyCode | str | None) -> str | None:
        if key is None:
            return None
        if isinstance(key, str):
            return key.lower()
        char = getattr(key, "char", None)
        if char:
            return char.lower()
        return getattr(key, "name", None)

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode | str | None) -> None:
        name = self._key_name(key)
        if name in {"w", "a", "s", "d", "left", "right"}:
            with self._lock:
                self._pressed.add(name)

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode | str | None) -> None:
        name = self._key_name(key)
        if name is not None:
            with self._lock:
                self._pressed.discard(name)

    def poll(self, *, max_vx: float, max_vy: float, max_yaw: float) -> np.ndarray:
        with self._lock:
            pressed = self._pressed.copy()
        return command_from_pressed(
            pressed, max_vx=max_vx, max_vy=max_vy, max_yaw=max_yaw
        )

    def close(self) -> None:
        self._listener.stop()

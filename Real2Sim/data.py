"""Input validation and loading for synchronized joint trajectories."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from Real2Sim.config import NUM_JOINTS


@dataclass(frozen=True)
class Trajectory:
    time: np.ndarray
    target_position: np.ndarray
    measured_position: np.ndarray

    @property
    def dt(self) -> float:
        return float(np.mean(np.diff(self.time)))


def load_trajectory(path: str | Path) -> Trajectory:
    """Load and validate ``time``, ``target_position``, and ``measured_position``."""
    with np.load(path) as values:
        required = {"time", "target_position", "measured_position"}
        missing = required.difference(values.files)
        if missing:
            raise ValueError(f"Trajectory is missing arrays: {sorted(missing)}")
        time = np.asarray(values["time"], dtype=np.float64)
        target = np.asarray(values["target_position"], dtype=np.float64)
        measured = np.asarray(values["measured_position"], dtype=np.float64)

    if time.ndim != 1 or len(time) < 2:
        raise ValueError("time must be a one-dimensional array with at least 2 samples")
    expected = (len(time), NUM_JOINTS)
    if target.shape != expected or measured.shape != expected:
        raise ValueError(f"Position arrays must both have shape {expected}")
    if not all(np.all(np.isfinite(x)) for x in (time, target, measured)):
        raise ValueError("Trajectory arrays must contain only finite values")
    dt = np.diff(time)
    if np.any(dt <= 0) or not np.allclose(dt, dt.mean(), rtol=1e-3, atol=1e-7):
        raise ValueError("time must be strictly increasing and uniformly sampled")
    return Trajectory(time, target, measured)

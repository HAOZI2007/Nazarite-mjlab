"""XZ2 identification parameters and MuJoCo model settings."""

from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
XZ2_XML = PROJECT_ROOT / "Train/Nazarite/MJCF-Manager/Robots/XZ2/xmls/xz2.xml"
JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_shank_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_shank_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_shank_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_shank_joint",
)
NUM_JOINTS = len(JOINT_NAMES)
PARAMETER_NAMES = (
    tuple(f"armature_{name}" for name in JOINT_NAMES)
    + tuple(f"damping_{name}" for name in JOINT_NAMES)
    + tuple(f"frictionloss_{name}" for name in JOINT_NAMES)
    + tuple(f"encoder_bias_{name}" for name in JOINT_NAMES)
    + ("command_delay_steps",)
)
NUM_PARAMETERS = len(PARAMETER_NAMES)

# Bounds are deliberately conservative starting points; tighten them using
# motor specifications and calibration data before fitting hardware logs.
LOWER_BOUNDS = np.concatenate(
    (
        np.zeros(NUM_JOINTS),
        np.zeros(NUM_JOINTS),
        np.zeros(NUM_JOINTS),
        np.full(NUM_JOINTS, -0.1),
        np.array([0.0]),
    )
)
UPPER_BOUNDS = np.concatenate(
    (
        np.full(NUM_JOINTS, 0.1),
        np.full(NUM_JOINTS, 7.0),
        np.full(NUM_JOINTS, 0.5),
        np.full(NUM_JOINTS, 0.1),
        np.array([10.0]),
    )
)
DEFAULT_INITIAL_POSITION = np.array(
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
    dtype=np.float64,
)
SIM_TIMESTEP = 0.005
HIP_THIGH_KP = 32.5
HIP_THIGH_KD = 1.9
SHANK_KP = 35.5
SHANK_KD = 1.8
TORQUE_LIMIT = 31.7


def parameter_bounds(
    timestep: float = SIM_TIMESTEP, max_delay_s: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """Return parameter bounds, keeping the maximum physical delay at 50 ms."""
    if timestep <= 0 or max_delay_s < 0:
        raise ValueError("timestep must be positive and max_delay_s non-negative")
    lower = LOWER_BOUNDS.copy()
    upper = UPPER_BOUNDS.copy()
    upper[-1] = np.floor(max_delay_s / timestep + 1e-9)
    return lower, upper

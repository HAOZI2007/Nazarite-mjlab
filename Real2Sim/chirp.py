"""Generate a bounded XZ2 multi-joint linear-chirp command trajectory."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from Real2Sim.config import DEFAULT_INITIAL_POSITION, JOINT_NAMES, SIM_TIMESTEP, XZ2_XML

# XZ2-specific baseline excursions; the default 0.5 multiplier halves them.
_BASE_AMPLITUDE = np.tile(np.array([0.25, 0.5, 1.0]), 4)
_DIRECTION = np.array([1, 1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1])


@dataclass(frozen=True)
class Excitation:
    time: np.ndarray
    target_position: np.ndarray
    frequency: np.ndarray


def generate_chirp(
    duration: float = 20.0,
    timestep: float = SIM_TIMESTEP,
    min_frequency: float = 0.1,
    max_frequency: float = 10.0,
    amplitude_scale: float = 0.5,
    initial_position: np.ndarray = DEFAULT_INITIAL_POSITION,
) -> Excitation:
    """Return 12 synchronized chirp targets centered on XZ2's calibrated pose."""
    if duration <= 0 or timestep <= 0:
        raise ValueError("duration and timestep must be positive")
    if min_frequency <= 0 or max_frequency < min_frequency:
        raise ValueError("Frequencies must satisfy 0 < min_frequency <= max_frequency")
    if not 0 < amplitude_scale <= 1:
        raise ValueError("amplitude_scale must be in (0, 1]")
    steps_float = duration / timestep
    if not np.isclose(steps_float, round(steps_float), atol=1e-8):
        raise ValueError("duration must be an integer multiple of timestep")

    model = mujoco.MjModel.from_xml_path(str(XZ2_XML))
    joint_ids = np.asarray([model.joint(name).id for name in JOINT_NAMES])
    joint_limits = model.jnt_range[joint_ids]
    center = np.asarray(initial_position, dtype=np.float64)
    if center.shape != (len(JOINT_NAMES),):
        raise ValueError(f"initial_position must have shape ({len(JOINT_NAMES)},)")

    time = np.arange(round(steps_float) + 1, dtype=np.float64) * timestep
    slope = (max_frequency - min_frequency) / duration
    phase = 2 * np.pi * (min_frequency * time + 0.5 * slope * time**2)
    frequency = min_frequency + slope * time
    amplitude = amplitude_scale * _BASE_AMPLITUDE
    target = center + np.sin(phase)[:, None] * (_DIRECTION * amplitude)[None, :]
    if np.any(target < joint_limits[:, 0]) or np.any(target > joint_limits[:, 1]):
        raise ValueError("Generated chirp exceeds an XZ2 joint limit")
    return Excitation(time=time, target_position=target, frequency=frequency)


def save_chirp(excitation: Excitation, output: str | Path) -> Path:
    """Save command targets for a hardware collector to replay and log."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        time=excitation.time,
        target_position=excitation.target_position,
        joint_names=np.asarray(JOINT_NAMES),
        frequency=excitation.frequency,
    )
    return output


def save_chirp_csv(excitation: Excitation, output: str | Path) -> Path:
    """Save a named target CSV for the standalone C++ hardware collector."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", *JOINT_NAMES))
        writer.writerows(
            (time, *position)
            for time, position in zip(
                excitation.time, excitation.target_position, strict=True
            )
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/xz2_chirp_targets.npz")
    parser.add_argument(
        "--format",
        choices=("npz", "csv"),
        default=None,
        help="Defaults to csv for .csv output paths and npz otherwise.",
    )
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--timestep", type=float, default=SIM_TIMESTEP)
    parser.add_argument("--min-frequency", type=float, default=0.1)
    parser.add_argument("--max-frequency", type=float, default=10.0)
    parser.add_argument(
        "--amplitude-scale",
        type=float,
        default=0.5,
        help="Scale relative to conservative XZ2 baseline amplitudes; default halves them.",
    )
    args = parser.parse_args()
    excitation = generate_chirp(
        duration=args.duration,
        timestep=args.timestep,
        min_frequency=args.min_frequency,
        max_frequency=args.max_frequency,
        amplitude_scale=args.amplitude_scale,
    )
    output_format = args.format or Path(args.output).suffix.lstrip(".") or "npz"
    if output_format == "csv":
        path = save_chirp_csv(excitation, args.output)
    else:
        path = save_chirp(excitation, args.output)
    swing = np.max(
        np.abs(excitation.target_position - DEFAULT_INITIAL_POSITION), axis=0
    )
    print(f"Saved {len(excitation.time)} XZ2 command samples to {path}")
    print(f"Maximum joint excursions [rad]: {np.round(swing, 3).tolist()}")


if __name__ == "__main__":
    main()

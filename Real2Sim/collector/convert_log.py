"""Validate IM6014 collector CSV data and convert it to the fitter NPZ format."""

import argparse
import csv
from pathlib import Path

import numpy as np

from Real2Sim.config import JOINT_NAMES, SIM_TIMESTEP


def convert_log(
    input_path: str | Path,
    output_path: str | Path,
    expected_timestep: float = SIM_TIMESTEP,
    max_feedback_age_ms: float = 10.0,
    max_cycle_jitter_ms: float = 1.0,
) -> Path:
    """Validate a collector log before creating a trajectory NPZ."""
    input_path = Path(input_path)
    with input_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"time_s", "cycle_jitter_ms"}
        for name in JOINT_NAMES:
            required.update((f"target_{name}", f"measured_{name}"))
            required.add(f"feedback_age_ms_{name}")
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Collector CSV is missing columns: {sorted(missing)}")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("Collector CSV must contain at least two samples")

    time = np.asarray([float(row["time_s"]) for row in rows], dtype=np.float64)
    target = np.asarray(
        [[float(row[f"target_{joint}"]) for joint in JOINT_NAMES] for row in rows],
        dtype=np.float64,
    )
    measured = np.asarray(
        [[float(row[f"measured_{joint}"]) for joint in JOINT_NAMES] for row in rows],
        dtype=np.float64,
    )
    ages = np.asarray(
        [
            [float(row[f"feedback_age_ms_{joint}"]) for joint in JOINT_NAMES]
            for row in rows
        ],
        dtype=np.float64,
    )
    jitter = np.asarray([float(row["cycle_jitter_ms"]) for row in rows])
    arrays = (time, target, measured, ages, jitter)
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("Collector CSV contains non-finite values")
    dt = np.diff(time)
    if not np.allclose(dt, expected_timestep, rtol=0.0, atol=1e-7):
        raise ValueError(
            f"Collector timestep must be {expected_timestep:g} s; "
            f"observed range {dt.min():g}–{dt.max():g} s"
        )
    if np.max(ages) > max_feedback_age_ms:
        raise ValueError(
            f"Feedback age {np.max(ages):.3f} ms exceeds {max_feedback_age_ms:g} ms"
        )
    if np.max(np.abs(jitter)) > max_cycle_jitter_ms:
        raise ValueError(
            f"Cycle jitter {np.max(np.abs(jitter)):.3f} ms exceeds "
            f"{max_cycle_jitter_ms:g} ms"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        time=time,
        target_position=target,
        measured_position=measured,
        joint_names=np.asarray(JOINT_NAMES),
        control_period_s=expected_timestep,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="real2sim_collector CSV")
    parser.add_argument("--output", required=True, help="fitter NPZ output")
    parser.add_argument("--timestep", type=float, default=0.005)
    parser.add_argument("--max-feedback-age-ms", type=float, default=10.0)
    parser.add_argument("--max-cycle-jitter-ms", type=float, default=1.0)
    args = parser.parse_args()
    path = convert_log(
        args.input,
        args.output,
        args.timestep,
        args.max_feedback_age_ms,
        args.max_cycle_jitter_ms,
    )
    print(f"Validated and saved {path}")


if __name__ == "__main__":
    main()

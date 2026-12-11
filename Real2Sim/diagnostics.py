"""Replay fit results against recorded XZ2 trajectories and save diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from Real2Sim.config import JOINT_NAMES
from Real2Sim.data import load_trajectory
from Real2Sim.integration import load_fit
from Real2Sim.simulator import XZ2BatchReplay


def evaluate_fit(
    data_path: str | Path,
    parameter_path: str | Path,
    output_dir: str | Path,
    device: str | None = None,
) -> dict:
    """Save per-joint tracking scores, a comparison plot, and replay arrays."""
    import torch

    trajectory = load_trajectory(data_path)
    fitted = load_fit(parameter_path)
    values = fitted["values"][None, :]
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    replay = XZ2BatchReplay(population_size=1, device=device)
    scores, simulated = replay.score(trajectory, values, return_states=True)
    errors = simulated[0] - trajectory.measured_position
    joint_rmse = np.sqrt(np.mean(errors**2, axis=0))
    target_rmse = np.sqrt(
        np.mean(
            (trajectory.target_position - trajectory.measured_position) ** 2, axis=0
        )
    )
    summary = {
        "data": str(Path(data_path).resolve()),
        "parameters": str(Path(parameter_path).resolve()),
        "samples": len(trajectory.time),
        "timestep_s": trajectory.dt,
        "delay_steps": fitted["delay_steps"],
        "delay_ms": fitted["delay_ms"],
        "global_rmse_rad": float(np.sqrt(scores[0])),
        "target_vs_measured_rmse_rad": float(np.sqrt(np.mean(target_rmse**2))),
        "joint_rmse_rad": {
            name: float(value)
            for name, value in zip(JOINT_NAMES, joint_rmse, strict=True)
        },
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (output_dir / "joint_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("joint", "simulation_rmse_rad", "target_rmse_rad"))
        writer.writerows(zip(JOINT_NAMES, joint_rmse, target_rmse, strict=True))
    np.savez_compressed(
        output_dir / "replay.npz",
        time=trajectory.time,
        target_position=trajectory.target_position,
        measured_position=trajectory.measured_position,
        simulated_position=simulated[0],
        joint_names=np.asarray(JOINT_NAMES),
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 3, figsize=(15, 12), sharex=True)
    for index, axis in enumerate(axes.flat):
        axis.plot(
            trajectory.time, trajectory.measured_position[:, index], label="measured"
        )
        axis.plot(
            trajectory.time, trajectory.target_position[:, index], "--", label="target"
        )
        axis.plot(trajectory.time, simulated[0, :, index], label="simulated")
        axis.set_title(f"{JOINT_NAMES[index]} | RMSE {joint_rmse[index]:.4f} rad")
        axis.set_ylabel("Position [rad]")
        axis.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Time [s]")
    axes[-1, 1].set_xlabel("Time [s]")
    axes[-1, 2].set_xlabel("Time [s]")
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "tracking_comparison.png", dpi=160)
    plt.close(figure)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--parameters", required=True)
    parser.add_argument("--output", default="logs/real2sim/xz2/diagnostics")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    summary = evaluate_fit(args.data, args.parameters, args.output, args.device)
    print(f"Global replay RMSE: {summary['global_rmse_rad']:.6g} rad")
    print(f"Diagnostics saved in {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

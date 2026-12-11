"""Fit XZ2 actuator parameters from synchronized position trajectories."""

import argparse
import csv
from pathlib import Path

import numpy as np

from Real2Sim.config import (
    PARAMETER_NAMES,
    parameter_bounds,
)
from Real2Sim.data import load_trajectory
from Real2Sim.diagnostics import evaluate_fit
from Real2Sim.integration import export_parameter_bundle
from Real2Sim.optim import CMAES
from Real2Sim.simulator import XZ2BatchReplay


def fit(
    data_path: str | Path,
    output_dir: str | Path,
    generations: int = 100,
    seed: int = 0,
    population_size: int = 128,
    device: str | None = None,
    validation_data: str | Path | None = None,
) -> np.ndarray:
    """Run bounded CMA-ES with one mjlab world per population member."""
    trajectory = load_trajectory(data_path)
    lower, upper = parameter_bounds()
    if device is None:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    optimizer = CMAES(
        np.zeros(len(PARAMETER_NAMES)),
        sigma=0.5,
        seed=seed,
        population_size=population_size,
    )
    replay = XZ2BatchReplay(population_size=population_size, device=device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score = np.inf
    best_parameters = None
    history = []

    for generation in range(generations):
        samples = optimizer.ask()
        normalized = np.tanh(samples)
        bounded = lower + (normalized + 1.0) * 0.5 * (upper - lower)
        scores = replay.score(trajectory, bounded)
        order = np.argsort(scores)
        optimizer.update_distribution(samples[order])
        winner = int(order[0])
        if scores[winner] < best_score:
            best_score = float(scores[winner])
            best_parameters = bounded[winner].copy()
        history.append((generation, best_score, float(scores.mean())))
        print(
            f"generation={generation:03d} best_mse={best_score:.8g} "
            f"mean_mse={scores.mean():.8g} sigma={optimizer.sampler.sigma:.5g}"
        )

    assert best_parameters is not None
    np.savez(
        output_dir / "best_parameters.npz",
        names=np.asarray(PARAMETER_NAMES),
        values=best_parameters,
        best_mse=best_score,
    )
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("generation", "best_mse", "population_mean_mse"))
        writer.writerows(history)
    export_parameter_bundle(output_dir / "best_parameters.npz", output_dir)
    if validation_data is not None:
        evaluate_fit(
            validation_data,
            output_dir / "best_parameters.npz",
            output_dir / "validation",
            device,
        )
    return best_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Input synchronized .npz file")
    parser.add_argument("--output", default="logs/real2sim/xz2")
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=128)
    parser.add_argument(
        "--device", default=None, help="mjlab device, e.g. cuda:0 or cpu"
    )
    parser.add_argument("--validation-data", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    fit(
        args.data,
        args.output,
        args.generations,
        args.seed,
        args.population_size,
        args.device,
        args.validation_data,
    )


if __name__ == "__main__":
    main()

"""Train the XZ1 velocity estimator from episode-separated NPZ files."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import EpisodeDataset
from .networks import LinVelEstimator


def _files(values: list[str]) -> list[Path]:
    paths = [Path(value) for value in values]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Dataset episode files not found: {missing}")
    return paths


def train(args: argparse.Namespace) -> Path:
    device = torch.device(args.device)
    train_data = EpisodeDataset(_files(args.train))
    valid_data = EpisodeDataset(_files(args.valid))
    if len(train_data) == 0 or len(valid_data) == 0:
        raise ValueError("Training and validation datasets must both be non-empty")

    input_mean = train_data.x.mean(dim=(0, 1))
    input_std = train_data.x.std(dim=(0, 1), unbiased=False).clamp_min(1.0e-4)
    target_mean = train_data.y.mean(dim=0)
    target_std = train_data.y.std(dim=0, unbiased=False).clamp_min(1.0e-4)
    model = LinVelEstimator(device=str(device))
    model.set_normalization(input_mean, input_std, target_mean, target_std)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    valid_loader = DataLoader(valid_data, batch_size=args.batch_size)
    model.train()
    best_mae = float("inf")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        for x, target in train_loader:
            x, target = x.to(device), target.to(device)
            pred = model(x)
            loss = torch.nn.functional.smooth_l1_loss(
                (pred - model.target_mean) / model.target_std,
                (target - model.target_mean) / model.target_std,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

        model.eval()
        errors = []
        with torch.no_grad():
            for x, target in valid_loader:
                errors.append((model(x.to(device)) - target.to(device)).abs())
        axis_mae = torch.cat(errors).mean(dim=0)
        overall_mae = float(axis_mae.mean())
        print(
            f"epoch={epoch} val_mae_xyz="
            f"{axis_mae.cpu().tolist()} m/s val_mae={overall_mae:.5f} m/s",
            flush=True,
        )
        if overall_mae < best_mae:
            best_mae = overall_mae
            torch.save(
                {
                    "model": model.state_dict(),
                    "input_dim": 228,
                    "frame_dim": 57,
                    "history_length": 4,
                    "target": "root_link_lin_vel_b_m_per_s",
                    "val_mae_xyz": axis_mae.cpu(),
                    "train_episode_files": [str(path) for path in _files(args.train)],
                    "valid_episode_files": [str(path) for path in _files(args.valid)],
                },
                output,
            )
        model.train()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--valid", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error("epochs/batch-size must be positive and learning-rate must be > 0")
    print(f"saved best validation checkpoint to {train(args)}")


if __name__ == "__main__":
    main()

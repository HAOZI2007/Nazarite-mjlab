"""Export an XZ2 SuperMimic training checkpoint for sim2sim."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from sim2sim.shared.config import ROOT

RUN = ROOT / "logs/rsl_rl/Nazarite-XZ2-SuperMimic-Rough/2026-12-24_09-56-16"
DESTINATION = ROOT / "sim2sim/xz2/supermimic-moe"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "model_77000.pt")
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    exporter = importlib.import_module(
        "nazarite.NZ-tasks.SuperMimic-Moe.xz2.rl.deployment"
    )
    paths = exporter.export_checkpoint(args.checkpoint, args.output)
    for kind, path in paths.items():
        print(f"[{kind}] {path}")


if __name__ == "__main__":
    main()

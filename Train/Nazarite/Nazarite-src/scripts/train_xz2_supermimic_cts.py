"""Train the standalone XZ2 SuperMimic CTS task."""

import sys
from importlib import import_module


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: train_xz2_supermimic_cts.py "
            "Nazarite-XZ2-SuperMimic-CTS-Moe-{Flat,Rough} [options]"
        )
    cli = import_module("nazarite.NZ-tasks.SuperMimic-CTS-Moe.xz2.cli")
    cli.train_main(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    main()

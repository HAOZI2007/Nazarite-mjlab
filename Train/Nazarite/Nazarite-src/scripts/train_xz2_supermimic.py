"""Train the XZ2 SuperMimic task from Nazarite-src."""

import importlib
import sys


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: python scripts/train_xz2_supermimic.py "
            "Nazarite-XZ2-SuperMimic-Flat|Nazarite-XZ2-SuperMimic-Rough [options]"
        )
    cli = importlib.import_module(
        "nazarite.NZ-tasks.SuperMimic-Moe.xz2.cli"
    )
    cli.train_main(sys.argv[1], sys.argv[2:])


if __name__ == "__main__":
    main()

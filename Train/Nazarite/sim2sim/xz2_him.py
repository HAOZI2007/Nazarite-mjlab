"""Compatibility launcher for :mod:`sim2sim.xz2.him.main`."""

import importlib as _importlib
import sys as _sys

if __name__ == "__main__":
    _importlib.import_module("sim2sim.xz2.him.main").main()
else:
    _sys.modules[__name__] = _importlib.import_module("sim2sim.xz2.him.main")

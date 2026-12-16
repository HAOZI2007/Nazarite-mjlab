"""Compatibility package alias for TGI XZ1."""
import importlib as _importlib
import sys as _sys
_sys.modules[__name__] = _importlib.import_module("nazarite.TGI.xz1.world_model")

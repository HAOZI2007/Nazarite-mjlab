"""Compatibility alias for the XZ1 TGI implementation."""
import importlib as _importlib
import sys as _sys
_sys.modules[__name__] = _importlib.import_module("nazarite.TGI.xz1.policy_io_reference")

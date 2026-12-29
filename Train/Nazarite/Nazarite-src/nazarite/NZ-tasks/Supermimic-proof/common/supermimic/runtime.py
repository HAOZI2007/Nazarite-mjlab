"""Optional CUDA compilation setup for the migrated training entrypoint."""

import os
from pathlib import Path


def configure_compile_cache() -> None:
    """Place compiler caches beside the project logs unless already configured."""
    root = Path.cwd() / "logs/supermimic_compile_cache"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(root / "inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(root / "triton"))


def configure_cuda_libdevice() -> None:
    """Set Triton's libdevice path when a local CUDA toolkit provides it."""
    if "TRITON_LIBDEVICE_PATH" in os.environ:
        return
    root = Path(
        os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    )
    library = root / "nvvm/libdevice/libdevice.10.bc"
    if library.is_file():
        os.environ["TRITON_LIBDEVICE_PATH"] = str(library.resolve())

"""Choose between the Rust core (`bytepair._core`) and the pure-Python reference.

`BYTEPAIR_PURE=1` forces the reference everywhere; `backend="python"|"rust"` on `Encoding`
and `train_bpe` chooses per object (the differential tests use both).
"""

from __future__ import annotations

import os
from types import ModuleType
from typing import Literal

Backend = Literal["rust", "python"]

_core: ModuleType | None
try:
    from . import _core  # type: ignore[attr-defined]
except ImportError:  # source checkout without a build, or an unsupported platform
    _core = None

_PURE = os.environ.get("BYTEPAIR_PURE") == "1"
DEFAULT: Backend = "rust" if _core is not None and not _PURE else "python"


def resolve(backend: Backend | None) -> Backend:
    if backend is None:
        return DEFAULT
    if backend not in ("rust", "python"):
        raise ValueError(f"backend must be 'rust' or 'python', not {backend!r}")
    if backend == "rust" and _core is None:
        raise ImportError("the Rust core is not built; reinstall bytepair or use backend='python'")
    return backend


def core() -> ModuleType:
    if _core is None:
        raise ImportError("the Rust core is not built")
    return _core

"""Bind the executing project before the legacy proposal helper imports shared code."""

import sys
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent


@contextmanager
def local_imports():
    # The shared release reader prepends the lung code directory to sys.path.
    # Restore the caller's path after each import. Do not redirect data or writes.
    previous = sys.path.copy()
    try:
        sys.path.insert(0, str(HERE))
        yield
    finally:
        sys.path[:] = previous


def require_local(*modules):
    for mod in modules:
        if Path(mod.__file__).resolve().parent != HERE:
            raise ValueError("Module outside current study: " + mod.__name__)
    if any(getattr(mod, "HERE", HERE) != HERE for mod in modules):
        raise ValueError("Different results directory")

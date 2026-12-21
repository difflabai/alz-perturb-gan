"""Prepare either the local numerical diagnostic or the published package."""

import hashlib
import sys
from importlib.metadata import version
from pathlib import Path

from precision_package import FIX, PRIOR, WHEEL, prepare

HERE = Path(__file__).resolve().parent
SOURCE = "9fdd1c24ecff45e39e67cdda860fe84c2db73d1f"


def configure(wheel, work):
    if "particlegan" in sys.modules:
        raise RuntimeError("Start with a new process")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    if digest == WHEEL:
        prepare(wheel, work)
        release = {"source": SOURCE, "package": "local diagnostic", "base": WHEEL}
        if version("particlegan") != "0.19.0":
            raise RuntimeError("Use 0.19.0 to reproduce the local diagnostic")
    else:
        from active_release import RELEASE, WHEEL_SHA256, audit

        audit(wheel)
        release = {"package": RELEASE, "wheel": WHEEL_SHA256}
    import particlegan

    src = Path(particlegan.__file__).resolve().parents[1] / PRIOR
    if hashlib.sha256(src.read_bytes()).hexdigest() != FIX:
        raise ValueError("Different implementation")
    return dict(prior=FIX, **release)

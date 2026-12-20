"""Prepare a disposable source tree from the pinned wheel for a numerical diagnostic."""

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

WHEEL = "c2e5b72b48c23f96ed63e1dff03a1dbc17fe6a707843c09b1b2050c4cb0727a4"
PATCH = Path(__file__).resolve().parent / "numerics" / "pg019-burg.diff"
PRIOR = "particlegan/_unified_v21/prior.py"
FIX = "8094d97fb8dadeee90f37d13dc7556b2d45af1d9a1aaacd84b64b9884c6a2c6c"
SOURCE = {
    "base_wheel": WHEEL,
    "patch": "bc9c4f3f6da2c576e3321542d58d4bdb3179537232aad727b8e4675fbddb7889",
    "prior": FIX,
    "build": "local precision diagnostic",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(wheel, root):
    if (
        "particlegan" in sys.modules
        or digest(wheel) != WHEEL
        or digest(PATCH) != SOURCE["patch"]
    ):
        raise ValueError("Need a fresh process and pinned sources")
    with zipfile.ZipFile(wheel) as z:
        names = [n for n in z.namelist() if n.endswith(".py")]
        if len(names) != 280 or len(set(names)) != len(names):
            raise ValueError("Changed wheel contents")
        z.extractall(root, names)
        subprocess.run(
            ["git", "apply", "--whitespace=error", str(PATCH)], cwd=root, check=True
        )
        for n in names:
            if n == PRIOR:
                if digest(root / n) != FIX:
                    raise ValueError("Wrong precision change")
            elif z.read(n) != (root / n).read_bytes():
                raise ValueError("Unexpected source change")
    sys.path.insert(0, str(root))
    import particlegan

    if Path(particlegan.__file__).resolve() != root / "particlegan/__init__.py":
        raise ValueError("Imported the wrong copy")
    print("Local precision diagnostic. The installed wheel is unchanged.", flush=True)

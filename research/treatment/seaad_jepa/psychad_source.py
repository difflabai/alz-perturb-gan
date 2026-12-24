"""Pin both the archive and the decoded contents of a CELLxGENE export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from prepare import check

PSYCHAD_SHA = "9f0089cca6d2d9a824004e78108c57ea1d9ab9d9e6c165c49cb636c595cf01d7"
CONTENT_SHA = "4c0ce85a58386ed43fc53960636b6ccb9be82fb054e2b45aa2b9b6dfeed026c5"


def decoded_sha(path: Path):
    """Allow HDF5 metadata or compression differences, never different rows."""
    h = hashlib.sha256()
    with h5py.File(path, "r") as f:
        x = f["X"]
        check(x.attrs["encoding-type"] == "csr_matrix", "Unexpected sparse format")
        h.update(np.asarray(x.attrs["shape"], dtype="<i8").tobytes())
        # Order, every recorded count and all labels have to match.
        for name in ("indptr", "indices", "data"):
            y = x[name]
            h.update(name.encode())
            h.update(len(y).to_bytes(8, "little"))
            for start in range(0, len(y), 1 << 20):
                a = y[start : start + (1 << 20)]
                b = np.asarray(a, dtype="<i8")
                check(np.array_equal(a, b), "Nonintegral sparse data")
                h.update(b.tobytes())
        for key in ("obs", "var"):
            table = f[key]
            for name in sorted(table):
                h.update((key + "/" + name).encode())
                y = table[name]
                if isinstance(y, h5py.Group):
                    code = y["codes"][:]
                    check(code.min() >= 0, "Missing category")
                    a = y["categories"].asstr()[:][code]
                else:
                    a = y.asstr()[:] if y.dtype.kind in "OS" else y[:]
                h.update(
                    json.dumps(
                        a.tolist(),
                        ensure_ascii=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode()
                )
    return h.hexdigest()


def verify(path):
    with Path(path).open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != PSYCHAD_SHA:
        check(decoded_sha(path) == CONTENT_SHA, "Wrong PsychAD release or subset")
    return path

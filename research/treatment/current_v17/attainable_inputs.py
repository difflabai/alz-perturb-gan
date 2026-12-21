"""Reconstruct the original 16 component ranks as integers without reading grades."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "attainable"
SOURCE = HERE / "components/predictions"
FEATURES = [
    a + " " + b
    for a in ("Joint", "Product", "Minimum")
    for b in (
        "First logistic",
        "First forest",
        "First boosting",
        "Full logistic",
        "Full forest",
    )
] + ["Product consensus"]
DOM = HERE / "choice/dominance.csv.gz"
KEYS = HERE / "recheck/keys.csv.gz"
TRIAL = HERE / "ATTAINABLE_PLAN.md"
LOCK = P / "lock.json"


def stamp(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p, **kwargs):
    return pd.read_csv(p, keep_default_na=False, float_precision="round_trip", **kwargs)


def save(p, x, check):
    if isinstance(x, pd.DataFrame):
        data = x.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    else:
        data = (
            json.dumps(
                x,
                sort_keys=True,
                indent=None if p.suffix == ".gz" else 2,
                allow_nan=False,
            )
            + "\n"
        )
    b = data.encode("utf8")
    if p.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    if check:
        if b != p.read_bytes():
            raise ValueError(f"Changed {p.name}")
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)


def ranks(a, b):
    """Exact numerators share one positive denominator for this complete panel."""
    if (
        a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
        or len(a) < 1
        or not all(np.isfinite(x).all() for x in [a, b])
    ):
        raise ValueError("Need complete measurements and a common training denominator")
    return np.column_stack(
        [
            np.searchsorted(y, x, side="left")
            + np.searchsorted(y, x, side="right")
            - len(a)
            for x, y in zip(b.T, np.sort(a, axis=0).T, strict=True)
        ]
    ).astype(np.int64)


def inputs():
    expected = json.loads((HERE / "components/inputs.json").read_text())["files"]
    references = [
        (DOM, HERE / "choice/lock.json", "choice/" + DOM.name),
        (KEYS, HERE / "recheck/materials.json", KEYS.name),
        (
            HERE / "components/inputs.json",
            HERE / "iteration/lock.json",
            "components/inputs.json",
        ),
    ]
    for p, registry, key in references:
        if stamp(p) != json.loads(registry.read_text())[key]:
            raise ValueError(f"Changed {p.name}")
    keys = read(KEYS, usecols=["key", "family", "fold"])
    dom = read(DOM).set_index("idx", verify_integrity=True).sort_index()
    if (
        not keys.key.is_unique
        or not keys.key.is_monotonic_increasing
        or not dom[["key", "fold"]].equals(keys[["key", "fold"]])
        or set(keys.fold) != set(range(4))
        or keys.groupby("family").fold.nunique().max() != 1
    ):
        raise ValueError("Wrong chemical family split, identity or tie order")
    for k in range(4):
        f = SOURCE / f"{k}-100-fit.csv.gz"
        if stamp(f) != expected[f.name]:
            raise ValueError("Changed inputs")
        z = read(f, usecols=["key", "training", "idx"] + FEATURES)
        pair = []
        for flag in (True, False):
            sub = z[z.training == flag]
            ref = keys[keys.fold.ne(k) == flag]
            if not np.array_equal(sub.idx, ref.index) or not np.array_equal(
                sub.key, ref.key
            ):
                raise ValueError("Mismatch in training or held keys")
            pair.append(sub[FEATURES].to_numpy(float))
        train, test = pair
        x = ranks(train, test)
        order = dom[dom.fold.eq(k)].copy()
        yield k, order, x, len(train)


def receipt():
    names = [
        TRIAL,
        DOM,
        KEYS,
        HERE / "components/inputs.json",
        HERE / "attainable_inputs.py",
        HERE / "attainable_search.py",
        HERE / "attainable_verify.py",
        P / "results.csv.gz",
        *[P / f"proofs-{k}.json.gz" for k in range(4)],
    ]
    return {str(p.relative_to(HERE)): stamp(p) for p in names}

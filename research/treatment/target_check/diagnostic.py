"""Separate numerical diagnostic on the searches that failed twice. No wheel edits."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from common import HERE, ROOT, STUDY, dump, load, read, sha
from panel import (
    FRESH,
    OMIT,
    PRIMARY,
    REPEAT,
    SLOTS,
    SUB,
    get_inputs,
    omitted,
    swapped,
    transformed,
)
from predict import calibrate, prepare

PRIOR_HASH = "d96e93c9b12450089b8dfb74da1646a2a8951dfd8ed8463c43ad86027017966b"
TOL = 1e-3


class Product:
    """Capture only the current local product, scoped to the one published function."""

    def __init__(self):
        self.left = None
        self.right = None
        self.steps = 0
        self.log = []
        self.linalg = SimpleNamespace(
            cholesky=self.factor, solve_triangular=torch.linalg.solve_triangular
        )

    def __getattr__(self, k):
        return getattr(torch, k)

    def bmm(self, x, y):
        self.left, self.right = x, y
        return torch.bmm(x, y)

    def factor(self, v):
        try:
            return torch.linalg.cholesky(v)
        except torch.linalg.LinAlgError:
            if self.left is None or self.right is None:
                raise
            a, b = self.left, self.right
            if (
                a.shape[-2:] != (16, 16)
                or v.dtype != torch.float32
                or not torch.equal(a.transpose(-1, -2), b)
                or not torch.isfinite(v).all()
            ):
                raise
            eye = torch.eye(16, device=a.device)
            product = torch.bmm(a, b)
            target = 0.5 * (product + product.transpose(-1, -2)) + TOL * eye
            if not torch.equal(v, target):
                raise
            gram = torch.bmm(a.double(), b.double())
            precise = 0.5 * (gram + gram.transpose(-1, -2)) + TOL * eye.double()
            L = torch.linalg.cholesky(precise)
            if not torch.isfinite(L).all():
                raise
            with torch.no_grad():
                failed = torch.linalg.cholesky_ex(v, check_errors=False).info.ne(0)
                if not failed.any():
                    raise ValueError("exception not reproduced")
                self.log.append(
                    {
                        "step": self.steps,
                        "failed": int(failed.sum()),
                        "batch": len(failed),
                        "maximum": float(v[failed].abs().max()),
                        "unchanged_diagonals": int(
                            (
                                (product.diagonal(dim1=-2, dim2=-1) + TOL)
                                == product.diagonal(dim1=-2, dim2=-1)
                            )[failed].sum()
                        ),
                        "error_after": float(
                            (L @ L.transpose(-1, -2) - precise).abs().max()
                        ),
                    }
                )
            return L.to(v.dtype)


@contextmanager
def repair():
    import particlegan._unified_v17.prior as m

    if sha(Path(m.__file__)) != PRIOR_HASH:
        raise ValueError("check upstream code before using numerical fallback")
    old = m._whitened_burg_pullback_v17
    tracker = Product()
    # No change to torch or other ParticleGAN computations. Resolve only this
    # function's tensor calls through a private object in this process.
    local = FunctionType(
        old.__code__,
        {**old.__globals__, "torch": tracker},
        old.__name__,
        old.__defaults__,
        old.__closure__,
    )
    local.__kwdefaults__ = old.__kwdefaults__

    def guarded(*args, **kw):
        tracker.steps += 1
        tracker.left = tracker.right = None
        try:
            return local(*args, **kw)
        finally:
            tracker.left = tracker.right = None

    with patch.object(m, old.__name__, guarded):
        yield tracker


def missing():
    x = read("attempts.csv")
    a = x[x.failure.notna()].groupby(["seed", "search"]).size()
    if len(a) and int(a.max()) > 2:
        raise ValueError("too many attempts")
    return [
        (int(seed), k == "original signals") for (seed, k), n in a.items() if n == 2
    ]


def run(check):
    tr, te = get_inputs()
    lock = load("lock.json")
    for n, h in lock["files"].items():
        if sha(HERE / n) != h:
            raise ValueError(n)
    sys.path.insert(0, str(ROOT / "repurpose"))
    from search import propose

    _, _, x, z = transformed(tr, te)
    sel = prepare(tr)
    fold = tr.fold.to_numpy()
    y = tr.direct.to_numpy()
    start = fold < 3
    roster = read("proposals.csv.gz")
    weights = []
    failures = []
    records = []
    history = []
    predictions = {}

    def evaluate(name, k, u, v, chosen, mode):
        pred, offset, slope = calibrate(u, y, v, chosen[None, :])
        weights.append(
            dict(
                model=name,
                inputs=mode,
                seed=k,
                intercept=float(offset[0]),
                slope=float(slope[0]),
                **dict(zip(SLOTS, chosen)),
            )
        )
        predictions[name] = pred[:, 0]

    for seed, prior in missing():
        base = FRESH if prior else PRIMARY
        group = "original signals" if prior else "all"
        chosen = roster[
            (roster.seed == seed)
            & roster.search.eq(group)
            & roster.method.eq("Selected examples")
        ][SLOTS].to_numpy()
        if chosen.shape != (24, 16):
            raise ValueError("training rows")
        use = omitted(sel) if prior else sel

        def top(w, k, n, use=use):
            m = fold == k
            pred = calibrate(use[start], y[start], use[m], w)[0]
            loss = ((pred - y[m, None]) ** 2).mean(0)
            return w[np.argsort(loss, kind="stable")[:n]]

        done = False
        with repair() as diag:
            try:
                for step, bank in propose(chosen, seed):
                    method = (
                        "Supplement "
                        + base
                        + (" " + str(step) if step != 1200 else "")
                        + REPEAT[seed]
                    )
                    history.extend(
                        dict(
                            method=method,
                            seed=seed,
                            step=step,
                            index=i,
                            **dict(zip(SLOTS, r)),
                        )
                        for i, r in enumerate(bank)
                    )
                    vec = top(top(bank, 3, 4), 4, 1)[0]
                    if prior:
                        evaluate(method, seed, omitted(x), omitted(z), vec, "original")
                    else:
                        evaluate(method, seed, x, z, vec, "all")
                        evaluate(
                            method.replace(PRIMARY, SUB),
                            seed,
                            swapped(x),
                            swapped(z),
                            vec,
                            "measured",
                        )
                        evaluate(
                            method.replace(PRIMARY, OMIT),
                            seed,
                            omitted(x),
                            omitted(z),
                            vec,
                            "original",
                        )
                    done = step == 1200
            except RuntimeError as err:
                if "Numerical failure at step" not in str(err):
                    raise
                failures.append({"method": base, "seed": seed, "reason": str(err)})
            if done and not diag.log:
                raise ValueError("no verified matrix error")
            records.extend(dict(method=base, seed=seed, **r) for r in diag.log)
            print(
                STUDY, base, seed, len(diag.log), "reached final step", done, flush=True
            )
    for name, a in predictions.items():
        if not np.isfinite(a).all():
            raise ValueError(name)
    frame = pd.concat(
        [te[["key", "name", "family"]], pd.DataFrame(predictions)], axis=1
    )
    orders = {
        name: list(te.key.iloc[np.argsort(-v, kind="stable")])
        for name, v in predictions.items()
    }
    lists = {}
    for tag, mask in [
        ("all", te.key.notna()),
        ("with proxy", te[SLOTS[12]].notna()),
        ("unseen targets", te.unseen),
    ]:
        keys = set(te.key[mask])
        if len(keys) >= 10:
            lists[tag] = {
                k: [key for key in v if key in keys][:10] for k, v in orders.items()
            }
    dump("supplement.csv", frame, check)
    dump(
        "repairs.csv",
        pd.DataFrame(
            records,
            columns=[
                "method",
                "seed",
                "step",
                "failed",
                "batch",
                "maximum",
                "unchanged_diagonals",
                "error_after",
            ],
        ),
        check,
    )
    dump(
        "supplement_weights.csv",
        pd.DataFrame(
            weights, columns=["model", "inputs", "seed", "intercept", "slope", *SLOTS]
        ),
        check,
    )
    dump(
        "supplement_examples.csv.gz",
        pd.DataFrame(history, columns=["method", "seed", "step", "index", *SLOTS]),
        check,
    )
    dump("supplement_orders.json", orders, check)
    dump("supplement_picks.json", lists, check)
    src = [
        "lock.json",
        "NUMERICS.md",
        "diagnostic.py",
        "supplement.csv",
        "repairs.csv",
        "supplement_weights.csv",
        "supplement_examples.csv.gz",
        "supplement_orders.json",
        "supplement_picks.json",
    ]
    dump(
        "extra_lock.json",
        {
            "study": STUDY,
            "missing": len(missing()),
            "failed": failures,
            "models": len(orders),
            "repairs": len(records),
            "files": {n: sha(HERE / n) for n in src},
        },
        check,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

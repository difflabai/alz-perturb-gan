"""Compare the locked refits with direct calculations on exactly the same drugs."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_limits as limits
    import target_quality as q
require_local(q, limits)
a = q.a
CONTROLS = ("origin", "nearby", "clinical", "measured", "line_generated")
P = q.OUT


def scores(comparisons, draws):
    z = comparisons.loc[comparisons.covered & ~comparisons.external].copy()
    v = draws[
        draws.arm.eq("target")
        & draws.step.eq(q.p.FINAL)
        & draws.covered
        & draws.trial.isin(z.trial)
    ]
    seeds = v.pivot(index="trial", columns="seed", values="value")
    if set(seeds.columns) != set(q.p.SEEDS) or set(seeds.index) != set(z.trial):
        raise ValueError("Incomplete seed pairs")
    z = z.join(seeds, on="trial", validate="1:1")
    if not np.isfinite(z[[*q.p.SEEDS, "target", "y", *CONTROLS]].to_numpy(float)).all():
        raise ValueError("Invalid prediction")
    np.testing.assert_allclose(
        z[list(q.p.SEEDS)].mean(axis=1), z.target, atol=1e-13, rtol=1e-13
    )
    if z.groupby("key").family.nunique().ne(1).any():
        raise ValueError("Split drug")
    rows = []
    for name, g in (("target", z), ("added", z[~z.structure])):
        ids = g.groupby("key").agg(family=("family", "first"))
        for method in ("target", *q.p.SEEDS):
            for baseline in CONTROLS:
                u = q.e.loss(g, [method, baseline]).join(ids)
                u["delta"] = u[method] - u[baseline]
                lo, hi = limits.intervals(u)
                byfamily = u.groupby("family").delta.agg(["sum", "size"])
                without = (u.delta.sum() - byfamily["sum"]) / (
                    len(u) - byfamily["size"]
                )
                rows.append(
                    {
                        "panel": name,
                        "model": "average" if method == "target" else str(method),
                        "control": baseline,
                        "drugs": len(u),
                        "families": len(byfamily),
                        "error": u[method].mean(),
                        "reference": u[baseline].mean(),
                        "change": u.delta.mean(),
                        "lower": lo,
                        "upper": hi,
                        "closer": int(u.delta.lt(0).sum()),
                        "minimum": without.min(),
                        "maximum": without.max(),
                        "largest_omission": without.idxmax(),
                    }
                )
    return pd.DataFrame(rows)


def run(check):
    q.verify(q.LOCK)
    q.verify(P / "forecasts.json")
    q.verify(limits.PATH)
    z = a.read(P / "comparisons.csv")
    draws = a.read(P / "individual.csv")
    a.publish(P / "robustness.csv", scores(z, draws), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)

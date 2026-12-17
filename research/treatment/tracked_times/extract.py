"""Open only early observations and development outcomes before the prediction lock."""

import argparse

import numpy as np

from metadata import annotate, connect, register, units
from panels import CELLS, CHANNELS, HERE, INDEX, TIMES, dump, read, sha, verify


def allowed(v, late):
    return (
        v.role.isin(["listed", "no features"]) & v.hours.ge(24)
        if late
        else (
            v.role.eq("development")
            | (v.role.isin(["listed", "no features"]) & v.hours.le(16))
        )
    )


def extract(late=False):
    c = connect()
    u = units(c)
    s = annotate()
    a = u[u.decision.eq("use")].merge(
        s[["aeid", "cell", "method", "hours"]], on="aeid", validate="m:1"
    )
    a = a[a.hours.isin(TIMES)]
    q = a[allowed(a, late)]
    if not late and q.loc[~q.role.eq("development"), "hours"].gt(16).any():
        raise ValueError("future")
    for tab, spec in [
        ("mc3", "m3id eb ep signal"),
        ("mc0", "m0id signal"),
        ("mc2", "m2id signal"),
    ]:
        register(c, tab, spec, True)
    c.register("requested", q)
    w = c.sql("""select q.*, v.signal as raw,y.signal as pre,x.signal from requested q join signals_mc3 x using(m3id)
 left join signals_mc0 v using(m0id) left join signals_mc2 y using(m2id)
 order by q.m3id""").df()
    if (
        len(w) != len(q)
        or not w.m3id.is_unique
        or not w.confirmed.eq(w.raw.notna() & w.pre.notna()).all()
    ):
        raise ValueError("well links")
    if not np.isfinite(w.signal).all():
        raise ValueError("signal")
    b = w[w.confirmed]
    np.testing.assert_allclose(b.raw, b.pre, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(b.pre, b.signal, rtol=1e-7, atol=1e-6)
    group = INDEX + ["role", "cell", "method", "hours", "aeid"]
    f = w.groupby(group, as_index=False).agg(
        reading=("signal", "median"),
        observations=("signal", "size"),
        minimum=("signal", "min"),
        maximum=("signal", "max"),
        original=("confirmed", "all"),
        plates=("apid", "nunique"),
        ids=("m3id", lambda s: "|".join(map(str, s))),
    )
    return f


def wide(f, times):
    y = f.pivot(index=INDEX, columns=["cell", "method", "hours"], values="reading")
    y.columns = [f"{c}_{s}_{t}" for c, s, t in y.columns]
    names = [f"{c}_{s}_{t}" for c in CELLS for s in CHANNELS for t in times]
    if set(y.columns) != set(names) or y.isna().any().any():
        raise ValueError("incomplete")
    return y[names].reset_index()


def run(late, check):
    verify()
    if late:
        for line in (HERE / "PREDICTIONS.sha256").read_text().splitlines():
            h, k = line.split("  ")
            if sha(k) != h:
                raise ValueError("prediction lock " + k)
    f = extract(late)
    s = read("series.csv.gz")
    for role, times, name in (
        [(["listed", "no features"], [24, 32, 40], "late")]
        if late
        else [
            (["development"], TIMES, "development"),
            (["listed", "no features"], [8, 16], "early"),
        ]
    ):
        v = f[f.role.isin(role)]
        a = wide(v, times)
        u = s[s.role.isin(role)].merge(a, on=INDEX, validate="1:1")
        if len(u) != len(s[s.role.isin(role)]):
            raise ValueError("missing")
        dump(name + ".csv.gz", u, check)
        print(name, len(u), v.observations.sum(), u.key.nunique())
    dump("late_ids.csv.gz" if late else "early_ids.csv.gz", f, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    p.add_argument("--late", action="store_true")
    args = p.parse_args()
    run(args.late, not args.write)

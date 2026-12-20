"""Measure warning precision in the added families using a different neuron assay."""

import argparse
import json

import numpy as np
import pandas as pd

from survival_base import HERE, B, L, N, P, manifest, save, stamp, table

Q = HERE / "amyloid_cross/outcomes.csv"
STUDIES = {
    k: s / "current_v17/three/picked.csv.gz"
    for k, s in zip(["Airway", "Bone", "Neuron"], [L, B, N], strict=True)
}
CUTS = ["bone", "neuron", "both", "low_warning", "high_warning"]
DRAWS = 10000
SEED = 20261220


def data():
    if json.loads((P / "lock.json").read_text()) != manifest():
        raise ValueError("Changed alerts")
    x = table(P / "alerts.csv")
    y = table(Q)[
        [
            "key",
            "name",
            "rows",
            "survival",
            "peptide",
            "joint",
            "ab42",
            "ratio",
            "repeated",
        ]
    ]
    w = x.merge(y, on=["key", "name", "rows"], how="left", validate="1:1")
    if (
        not w.key.equals(x.key)
        or not np.isfinite(w.survival).all()
        or not w.peptide.eq(w.ab42.le(0.8) & w.ratio.le(1)).all()
        or not w.joint.eq(w.survival.ge(0.9) & w.peptide).all()
    ):
        raise ValueError("Survival join or threshold mismatch")
    w["very_low"] = w.survival.lt(0.50)
    w["low_survival"] = w.survival.lt(0.90)
    return w


def subsets(w):
    y = w[w.maximum.notna()]
    for k, u in [
        ("Earlier", w[w.earlier]),
        ("Added", w[w.added]),
        ("New families", w[w.independent]),
        ("All three tests", y),
    ]:
        yield k, u
        yield k + " strict", u[u.strict_match]
    yield "All neurons", w
    yield "Missing bone", w[w.maximum.isna()]


def median_range(x, n):
    u = x.sort_values("survival")
    values = u.survival.to_numpy()
    j, keys = pd.factorize(u.family, sort=True)
    if len(keys) < 2:
        return np.nan, np.nan, 0
    b = np.random.default_rng(SEED)
    result = []
    for start in range(0, n, 500):
        weights = b.multinomial(
            len(keys), np.ones(len(keys)) / len(keys), min(500, n - start)
        )[:, j]
        cum = weights.cumsum(axis=1)
        s = cum[:, -1:]
        left = ((s - 1) // 2 >= cum).sum(1)
        right = (s // 2 >= cum).sum(1)
        result.extend((values[left] + values[right]) * 0.5)
    return *np.quantile(result, [0.025, 0.975]), len(result)


def describe(w, n):
    half = w.very_low
    low = w.low_survival
    mn, mx, b = median_range(w, n)
    return {
        "n": len(w),
        "families": w.family.nunique(),
        "very_low": int(half.sum()),
        "very_low_families": w.family[half].nunique(),
        "low": int(low.sum()),
        "low_families": w.family[low].nunique(),
        "tau": int(w.tau.sum()),
        "both_tau_peptide": int((w.tau & w.peptide).sum()),
        "peptide": int(w.peptide.sum()),
        "complete": int(w.joint.sum()),
        "median": w.survival.median() if len(w) else np.nan,
        "median_low": mn,
        "median_high": mx,
        "median_draws": b,
    }


def gaps(w, k, n):
    a = w.loc[w[k].notna()]
    flag = a[k].eq(True).to_numpy()
    out = {}
    if not flag.sum() or flag.all():
        return out
    i, keys = pd.factorize(a.family, sort=True)
    two = min(len(set(i[flag])), len(set(i[~flag]))) >= 2
    mat = np.stack(
        [
            flag,
            ~flag,
            flag & a.very_low,
            ~flag & a.very_low,
            flag & a.low_survival,
            ~flag & a.low_survival,
        ],
        axis=1,
    )
    groups = np.zeros((len(keys), mat.shape[1]), dtype=int)
    np.add.at(groups, i, mat.astype(int))
    point = groups.sum(0)
    if two:
        c = (
            np.random.default_rng(SEED).multinomial(
                len(keys), np.ones(len(keys)) / len(keys), n
            )
            @ groups
        )
        c = c[(c[:, 0] > 0) & (c[:, 1] > 0)]
    for key, j in [("very_low", 2), ("low", 4)]:
        out[key + "_difference"] = point[j] / point[0] - point[j + 1] / point[1]
        out[key + "_draws"] = 0
        if two and len(c):
            v = c[:, j] / c[:, 0] - c[:, j + 1] / c[:, 1]
            out[key + "_difference_low"], out[key + "_difference_high"] = np.quantile(
                v, [0.025, 0.975]
            )
            out[key + "_draws"] = len(v)
    return out


def grade(x, n=DRAWS):
    tab = []
    bytest = []
    for name, w in subsets(x):
        for status, flag in [
            ("Total", w.key.notna()),
            ("Both", w.both.eq(True)),
            ("Bone only", w.bone.eq(True) & ~w.neuron),
            ("Neuron only", w.bone.eq(False) & w.neuron),
            ("Neither", w.bone.eq(False) & ~w.neuron),
            ("Unknown", w.bone.isna()),
        ]:
            tab.append(dict(subset=name, group=status, **describe(w[flag], n)))
        for k in CUTS:
            pos = w[w[k].eq(True)]
            base = w[w[k].eq(False)]
            bytest.append(
                dict(
                    subset=name,
                    rule=k,
                    **describe(pos, n),
                    panel=len(w),
                    available=len(pos) + len(base),
                    unflagged=len(base),
                    unflagged_very_low=int(base.very_low.sum()),
                    unflagged_low=int(base.low_survival.sum()),
                    precision=pos.very_low.mean() if len(pos) else np.nan,
                    missed=int(base.very_low.sum()),
                    missing=int(w[k].isna().sum()),
                    missing_very_low=int(w.very_low[w[k].isna()].sum()),
                    **gaps(w, k, n),
                )
            )
    return pd.DataFrame(tab), pd.DataFrame(bytest)


def decision(t):
    u = t[t.subset.eq("New families")].set_index("rule", verify_integrity=True)
    r = u.loc["both"]
    checks = {
        "families": r.families >= 3,
        "events": r.very_low_families >= 2,
        "precision": r.precision > u.at["bone", "precision"]
        and r.precision > u.at["neuron", "precision"],
        "sensitivity": r.very_low >= r.missed and r.very_low > 0,
        "coverage": u.loc[["bone", "neuron", "both"], "missing"].eq(0).all(),
    }
    return {
        "validation_warranted": all(checks.values()),
        "tests": {k: bool(v) for k, v in checks.items()},
    }


def previous(x, n):
    info = []
    full = []
    for target, file in STUDIES.items():
        s = table(file)
        for r in [
            "ParticleGAN",
            "CellGemma only / ParticleGAN",
            "Count at 3.33",
            "Count at 10",
            "Starting winner",
        ]:
            q = s[s.fraction.eq(1) & s.rule.eq(r)][["key", "fold", "position", "hit"]]
            if len(q) != 20 or q.key.nunique() != 20:
                raise ValueError("Modified budget")
            v = q.merge(x, how="left", on="key", validate="1:1")
            z = v[v.survival.notna()]
            if not z.earlier.eq(True).all():
                raise ValueError("New drug in old panel")
            info.append(
                dict(
                    study=target,
                    rule=r,
                    selected=20,
                    missing=20 - len(z),
                    **describe(z, n),
                )
            )
            full.append(v.assign(study=target, rule=r))
    return pd.DataFrame(info), pd.concat(full, ignore_index=True)


def run(check):
    x = data()
    groups, stats = grade(x)
    old, scores = previous(x, DRAWS)
    d = decision(stats)
    d["provenance"] = {
        k: stamp(p)
        for k, p in {
            "predictions": P / "lock.json",
            "survival": Q,
            "script": HERE / "survival_eval.py",
            **STUDIES,
        }.items()
    }
    for k, v in [
        ("outcomes.csv", x),
        ("overlap.csv", groups),
        ("tests.csv", stats),
        ("earlier.csv", old),
        ("picks.csv.gz", scores),
        ("decision.json", d),
    ]:
        save(P / k, v, check)
    print(d["tests"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))

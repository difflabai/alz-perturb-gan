"""What can the first neuron reading tell us about the second and later pair?"""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from inputs import OBS, PRIME
from roster import HERE, ROOT, D, emit, read

DATA = ROOT.parents[1] / "paper_watch/drug_screen/results"
BASE = "First reading"
REG = "First reading regression"
FORWARD = "A first"
REVERSE = "B first"
SIMPLE = "Tau alone"
RULES = {
    BASE: "first_measurement_margin",
    REG: "trained_first_measurement",
    SIMPLE: "tau_alone",
}


def joint(a, b, c, d):
    if not np.isfinite(np.column_stack([a, b, c, d])).all():
        raise ValueError("Incomplete assay")
    return (np.maximum(a, b) < -2) & (np.minimum(c, d) >= -1)


def single(path, parents):
    x = read(DATA / path, usecols=["parent", "cas", "second_positive", *RULES.values()])
    if not x.parent.is_unique or x.second_positive.dtype != bool:
        raise ValueError("Duplicate parent or ambiguous outcome")
    a = parents.merge(
        x,
        left_on=["smiles", "code"],
        right_on=["parent", "cas"],
        validate="1:1",
        how="left",
    ).set_index("key")
    if a.isna().any().any():
        raise ValueError("Incomplete first measurement")
    return a[["second_positive", *RULES.values()]]


def pair():
    if D != "alz":
        raise ValueError(D)
    v = read(HERE / "compounds.csv", dtype={"code": str})[["key", "smiles", "code"]]
    a = single("retest_predictions.csv", v)
    b = single("retest_reverse_predictions.csv", v)
    for one, other in [(a, b), (b, a)]:
        m = one.first_measurement_margin
        if (
            not np.isfinite(one.to_numpy(dtype=float)).all()
            or ((m != 0) & ((m > 0) != other.second_positive)).any()
        ):
            raise ValueError("Inconsistent single call")
    c = read(DATA / "confirmation_subset.csv")
    calls = joint(
        c.confirm_tau1, c.confirm_tau2, c.confirm_viability1, c.confirm_viability2
    )
    if not np.array_equal(calls, c.confirmation_repeat_positive):
        raise ValueError("Later calls differ")
    mapped = v.merge(
        c[["parent", "cas", "confirmation_repeat_positive"]],
        left_on=["smiles", "code"],
        right_on=["parent", "cas"],
        validate="1:1",
    )
    if len(mapped) != len(c) or len(mapped) != 80:
        raise ValueError("Later identity changed")
    later = mapped.set_index("key").confirmation_repeat_positive.astype(int)
    return a, b, later


def ranking(frozen, one, first_pass):
    base = one[list(RULES.values())].rename(columns={v: k for k, v in RULES.items()})
    z = base[BASE].rank(pct=True)
    out = {}
    counts = frozen.groupby("rule").size()
    if not counts.eq(len(base)).all() or not base.index.is_unique:
        raise ValueError("Unbalanced panel")
    for rule, t in frozen.groupby("rule"):
        s = t.set_index("key").loc[base.index]
        if len(s) != len(base) or not np.isfinite(s.score).all():
            raise ValueError("Ambiguous rankings")
        stored = s["rank"]
        if sorted(stored) != list(range(1, len(base) + 1)):
            raise ValueError("Invalid ranks")
        out[rule] = -stored
        if rule in [PRIME, OBS]:
            r = s.score.rank(pct=True)
            out["First + " + rule] = ((z + r) / 2).round(13)
            out["First pass then " + rule] = first_pass.astype(int) * 2 - stored / len(
                base
            )
    scores = pd.concat([base, pd.DataFrame(out, index=base.index)], axis=1)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Missing scores")
    return scores


def counts(q):
    positive = q["second"].to_numpy()
    hits = q.both.to_numpy()
    later = q.later.dropna()
    return {
        "n": len(q),
        "families": q.family.nunique(),
        "hits_total": int(hits.sum()),
        "second_total": int(positive.sum()),
        "first_total": int(q["first"].sum()),
        "flags_total": int(q.flag.sum()),
        "later_total": len(later),
        "later_pass_total": int(later.sum()),
    }


def metrics(g):
    row = counts(g)
    for k, post in [(5, ""), (10, "10")]:
        top = g.head(k)
        row.update(
            {
                "hits" + post: int(top.both.sum()),
                "second" + post: int(top.second.sum()),
                "flags" + post: int(top.flag.sum()),
                "later" + post: int(top.later.sum()),
                "later_miss" + post: int(top.later.eq(0).sum()),
                "later_unknown" + post: int(top.later.isna().sum()),
                "chance_second" + post: float(
                    hypergeom.sf(
                        int(top.second.sum()) - 1, len(g), int(g.second.sum()), len(top)
                    )
                ),
            }
        )
    for v in ["second", "both"]:
        y = g[v].to_numpy(dtype=int)
        row["ap_" + v] = (
            (y * y.cumsum() / np.arange(1, len(g) + 1)).sum() / y.sum()
            if y.sum()
            else np.nan
        )
    selected = g[g.later.notna()]
    if len(selected) >= 5:
        row["later_subset5"] = int(selected.head(5).later.sum())
    return row


def repeat_cost(a):
    t = a[a["first"]]
    return {
        "second_tests": len(t),
        "saved": len(a) - len(t),
        "assays": len(a) + len(t),
        "second_found": int(t.second.sum()),
        "second_lost": int(a.second.sum() - t.second.sum()),
        "later_known_recovered": int(t.later.sum()),
        "later_unknown": int(t.later.isna().sum()),
        "later_known_missed": int(a.later.sum() - t.later.sum()),
        "chance_second": float(
            hypergeom.sf(int(t.second.sum()) - 1, len(a), int(a.second.sum()), len(t))
        ),
    }


def run(check=False):
    a, b, later = pair()
    x = read(HERE / "outcomes.csv", dtype={"code": str}).set_index("key")
    if not x.index.equals(a.index) or len(x) != 1516:
        raise ValueError("No matching keys")
    x = x[
        ["name", "family", "slot", "flag", "near", "usable_listing", "exposure"]
    ].copy()
    x["later"] = later
    x["both"] = a.second_positive & b.second_positive
    if not np.array_equal(x.both, x.slot.eq(1)):
        raise ValueError("Screen outcome changed")
    fixed = read(HERE / "predictions.csv.gz")
    fixed = fixed[fixed.fraction.eq(1)]
    results = []
    slots = []
    costs = []
    calls = []
    subset = []
    for direction, u, v in [(FORWARD, a, b), (REVERSE, b, a)]:
        x["second"] = u.second_positive
        x["first"] = v.second_positive
        calls.append(
            x.join(u[list(RULES.values())]).assign(direction=direction).reset_index()
        )
        for panel, p in [("all", "no RNA required"), ("near", "near")]:
            q = x if panel == "all" else x[x.near]
            models = fixed[fixed.pool.eq(p)]
            ranks = ranking(models, u.loc[q.index], q["first"])
            for pool, t in (
                [(panel, q), ("products", q[q.usable_listing])]
                if panel == "near"
                else [(panel, q)]
            ):
                labels = {"direction": direction, "pool": pool}
                costs.append({**labels, **counts(t), **repeat_cost(t)})
                for rule in ranks:
                    g = (
                        t.assign(value=ranks[rule])
                        .reset_index()
                        .sort_values(["value", "key"], ascending=[False, True])
                    )
                    g = g.assign(**labels, rule=rule, rank=np.arange(1, len(g) + 1))
                    results.append({**labels, "rule": rule, **metrics(g)})
                    slots.append(g.head(10))
                    subset.append(g[g.later.notna()])
    emit("first_calls.csv", pd.concat(calls, ignore_index=True), check)
    emit("first.csv", pd.DataFrame(results), check)
    emit("first_slots.csv", pd.concat(slots, ignore_index=True), check)
    emit("first_cost.csv", pd.DataFrame(costs), check)
    emit("later.csv", pd.concat(subset, ignore_index=True), check)
    print(
        pd.DataFrame(costs)[
            [
                "direction",
                "pool",
                "n",
                "hits_total",
                "second_tests",
                "saved",
                "second_lost",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

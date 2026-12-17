"""Rejoin the published readouts and resample whole chemical families."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from predict import (
    COMPS,
    HERE,
    MAIN,
    OLD,
    ROUND,
    SEED,
    STUDY,
    F,
    N,
    emit,
    lock,
    order,
    read,
)

B = 10000


def targets(t, project):
    o = t[["id", "key", "anchor"]].copy()
    o["flag"] = False
    if project == "copd":
        if (
            not t.anchor.isin([0.5, 5]).all()
            or t[["seen_z05", "seen_z5"]].isna().any().any()
        ):
            raise ValueError("Missing dose")
        o["measured"] = np.where(t.anchor.eq(0.5), t.seen_z05, t.seen_z5)
        o["slot"] = o.measured.gt(1.96).astype(float)
        o["flag"] = o.measured.lt(-1.96)
    elif project == "osteo":
        o["measured"] = t.seen_alp
        o["slot"] = np.select(
            [t.alp_high <= 0.7, t.alp_low > 0.7], [1.0, 0.0], default=np.nan
        )
        o["flag"] = t.mts_warning
    elif project == "alz":
        if not (t.n_pass.between(0, t.available) & t.available.le(3)).all():
            raise ValueError("Invalid run counts")
        o["measured"] = t.n_pass
        o["available"] = t.available
        o["slot"] = np.select(
            [t.n_pass >= 2, t.n_pass + (3 - t.available) < 2],
            [1.0, 0.0],
            default=np.nan,
        )
    else:
        raise ValueError(project)
    o["parent"] = o.groupby("key").slot.transform("max")
    o["outcome"] = o.slot.map({1.0: "pass", 0.0: "fail"}).fillna("unknown")
    return o


def adjudicate(levels, check):
    x = levels[["id", "key", "anchor"]].drop_duplicates().sort_values("id")
    t = x.merge(read("lincs/observed.csv"), on="key", validate="m:1")
    if len(t) != len(x) or not t.id.is_unique:
        raise ValueError("Lost keys")
    o = targets(t, STUDY)
    old = read(OLD / "outcomes.csv", dtype={"id": str})
    y = o[["id", "outcome"]].sort_values("id")
    if len(y.merge(old, validate="1:1")) != len(old):
        raise ValueError("Earlier call changed")
    if len(y) - len(old) != int(STUDY == "copd"):
        raise ValueError("Level count")
    emit(ROUND / "outcomes.csv", y, check)
    return o.drop(columns=["anchor", "key"])


def ap(y, w):
    # Each resampled copy of a family repeats all its compounds. Collapse copies at their observed rank.
    z = w * y
    n = z.sum(axis=1)
    return (z * z.cumsum(axis=1) / np.maximum(w.cumsum(axis=1), 1)).sum(
        axis=1
    ) / np.where(n > 0, n, np.nan)


def summarize(tab, panel):
    population = tab.drop_duplicates("key")
    fam = sorted(population.family.unique())
    families = len(fam)
    rand = np.random.default_rng(SEED)
    samples = rand.multinomial(families, np.ones(families) / families, size=B)
    counts = np.vstack([np.ones(families, dtype=int), samples])
    metrics = []
    ap_values = {}
    options = {}
    for method, t in tab.groupby("rule"):
        t = t.sort_values("rank")
        if (
            t.key.nunique() != len(population)
            or len(t) != len(population)
            or len(t) < 10
        ):
            raise ValueError("Unmatched set")
        first = t.iloc[:5]
        ten = t.iloc[:10]
        u = t[t.parent.notna()]
        w = counts[:, pd.Index(fam).get_indexer(u.family)]
        v = ap(u.parent.to_numpy(float), w)
        ap_values[method] = v
        options[method] = first
        hits = int(first.slot.sum())
        missing = int(first.slot.isna().sum())
        metrics.append(
            {
                "panel": panel,
                "rule": method,
                "n": len(t),
                "families": families,
                "positive": int(t.parent.sum()),
                "unresolved": int(t.parent.isna().sum()),
                "hits": hits,
                "unknown": missing,
                "max_hits": hits + missing,
                "hit_families": first[first.slot == 1].family.nunique(),
                "hit_any_level": int(first.parent.sum()),
                "flags": int(first.flag.sum()),
                "hits10": int(ten.slot.sum()),
                "unknown10": int(ten.slot.isna().sum()),
                "flags10": int(ten.flag.sum()),
                "ap": v[0],
                "draws": np.isfinite(v[1:]).sum(),
            }
        )
    intervals = []
    for m, v in ap_values.items():
        for ref in COMPS:
            if m == ref:
                continue
            z = v - ap_values[ref]
            lo, hi = (
                np.nanquantile(z[1:], [0.025, 0.975])
                if np.isfinite(z[1:]).any()
                else [np.nan, np.nan]
            )
            intervals.append(
                {
                    "panel": panel,
                    "rule": m,
                    "reference": ref,
                    "change": z[0],
                    "low": lo,
                    "high": hi,
                    "resamples": np.isfinite(z[1:]).sum(),
                }
            )
    overlap = []
    for m, n in itertools.combinations(options, 2):
        left, right = options[m], options[n]
        overlap.append(
            {
                "panel": panel,
                "left": m,
                "right": n,
                "same_drug": len(set(left.key) & set(right.key)),
                "same_level": len(set(left.id) & set(right.id)),
            }
        )
    return metrics, intervals, overlap


def evaluate(check=False):
    lock(True)
    v = read(HERE / "levels.csv.gz")
    ranks = read(HERE / "rankings.csv.gz")
    picks = json.loads((ROUND / "picks.json").read_text())
    if {k: x.id.head(5).tolist() for k, x in ranks.groupby("rule")} != picks:
        raise ValueError("Changed selections")
    outcome = adjudicate(v, check)
    panels = {"all": ranks, "near": order(v[v.within_two.gt(0)])}
    metrics, intervals, overlap = [], [], []
    slots = []
    for name, r in panels.items():
        t = r.merge(outcome, on="id", validate="m:1", how="left")
        if t.outcome.isna().any():
            raise ValueError("Lost labels")
        slots.append(t[t["rank"] <= 10].assign(panel=name))
        m, i, o = summarize(t, name)
        metrics += m
        intervals += i
        overlap += o
    df = pd.DataFrame(metrics)
    dif = pd.DataFrame(intervals)
    main = df.query("panel=='all'").set_index("rule")
    if not (main.n.eq(N) & main.families.eq(F)).all():
        raise ValueError("Coverage changed")
    tests = dif.query("panel=='all' and rule==@MAIN")
    a = main.loc[MAIN]
    gate = {
        "rule": MAIN,
        "more_hits": bool((a.hits > main.loc[COMPS, "hits"]).all()),
        "two_families": bool(a.hit_families >= 2),
        "positive_intervals": bool(len(tests) == len(COMPS) and tests.low.gt(0).all()),
        "adequate_events": bool(STUDY != "osteo" or a.positive >= 5),
    }
    gate["earns_followup"] = all(gate.values())
    emit("decision.json", gate, check)
    emit("results.csv", df, check)
    emit("intervals.csv", dif, check)
    emit("overlap.csv", pd.DataFrame(overlap), check)
    emit("slots.csv.gz", pd.concat(slots, ignore_index=True), check)
    print(STUDY, a.n, a.positive, a.unresolved, gate)
    print(
        main.loc[
            [
                MAIN,
                *COMPS,
                "Tissue + CellGemma",
                "Tissue + CellGemma + ParticleGAN",
                "ParticleGAN reversal",
                "CellGemma generated",
            ],
            ["hits", "flags", "unknown", "hits10", "ap"],
        ].round(3)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    evaluate(**vars(parser.parse_args()))

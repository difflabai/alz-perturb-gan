"""Evaluate archived selections on deliberately different readouts by disease."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from inputs import COMPS, MAIN, PRIME, SEED, check_sources
from roster import ANCHOR, HERE, ROOT, ROUND, D, emit, read

DRAWS = 10000


def call(t, d):
    a = t.copy()
    if d == "copd":
        if not np.isfinite(a[["donor1", "donor2a"]]).all().all():
            raise ValueError("Missing donor")
        a["target"] = a[["donor1", "donor2a"]].min(axis=1)
        a["slot"] = a.target.gt(1.96).astype(float)
        a["flag"] = a.target.lt(-1.96)
    elif d == "osteo":
        if not np.isfinite(a[["mts0", "mts14"]]).all().all():
            raise ValueError("Missing MTS")
        a["target"] = -a.alp
        a["slot"] = np.select(
            [a.alp_high.le(0.70), a.alp_low.gt(0.70)], [1.0, 0.0], default=np.nan
        )
        a["flag"] = a[["mts0", "mts14"]].min(axis=1).lt(0.7)
    elif d == "alz":
        if not np.isfinite(a[["worst_tau", "worst_viability"]]).all().all():
            raise ValueError("Missing measurements")
        a["target"] = np.minimum(-2 - a.worst_tau, 1 + a.worst_viability)
        a["slot"] = (a.worst_tau.lt(-2) & a.worst_viability.ge(-1)).astype(float)
        a["flag"] = a.worst_viability.lt(-1)
    else:
        raise ValueError(d)
    a["outcome"] = a.slot.map({1.0: "pass", 0.0: "fail"}).fillna("unknown")
    return a


def observed():
    v = read(HERE / "compounds.csv", dtype={"code": str}).query("test")
    if D == "copd":
        a = read("cell_checks/donors.csv")
        r = read(
            "growth/observed.csv",
            usecols=[
                "entry",
                "repurchase_increased_growth",
                "increased_bronchosphere_area",
                "increased_colony_formation",
            ],
        )
        x = v.merge(
            a.merge(r, how="left", on="entry", validate="1:1"),
            left_on="code",
            right_on="entry",
            validate="1:1",
        )
    elif D == "osteo":
        a = read(
            "morphology/responses.csv",
            dtype={"number": str},
            na_values=[""],
            usecols=["number", "alp", "alp_low", "alp_high", "mts0", "mts14"],
        )
        x = v.merge(a, left_on="code", right_on="number", validate="1:1")
    else:
        f = ROOT.parents[1] / "paper_watch/drug_screen/results/held_out_predictions.csv"
        a = read(
            f,
            usecols=[
                "parent",
                "cas",
                "source_rows",
                "worst_tau",
                "worst_viability",
                "hit",
            ],
        )
        x = v.merge(
            a, left_on=["smiles", "code"], right_on=["parent", "cas"], validate="1:1"
        ).drop(columns="parent")
    if len(x) != len(v) or not x.key.is_unique:
        raise ValueError("Outcome mapping")
    x = call(x, D)
    if D == "alz" and not np.array_equal(x.hit, x.slot.eq(1)):
        raise ValueError("Replicate calls differ")
    if D != "osteo":
        old = read("cell_checks/cells.csv")
        old = old[old.panel == ("Prestwick" if D == "copd" else "Tau")]
        q = x.merge(
            old,
            left_on="key",
            right_on="inchikey",
            suffixes=("", "_audit"),
            validate="1:1",
        )
        if (
            len(q) != len(old)
            or not q.outcome.eq(q.outcome_audit).all()
            or not q.flag.eq(pd.to_numeric(q.warning, errors="raise")).all()
        ):
            raise ValueError("Divergent cell labels")
    else:
        old = read("lincs/observed.csv", na_values=[""])
        q = x.merge(old, on="key", validate="1:1")
        np.testing.assert_allclose(q.alp, q.seen_alp, equal_nan=True)
    x = x.merge(
        read(HERE / "identity.csv")[["key", "status", "strict", "usable_listing"]],
        on="key",
        validate="1:1",
    )
    x = x.merge(
        read(HERE / "coverage.csv")[["key", "all", "near", "tight", "exact"]],
        on="key",
        validate="1:1",
    )
    clinical = read("parent_levels/current.csv", na_values=[""]).set_index("key")
    x["earlier"] = x.external_id.map(clinical.result).where(x.usable_listing)
    for k in ["free_peak_min_uM", "free_peak_max_uM"]:
        x[k] = x.external_id.map(clinical[k]).where(x.usable_listing)
    x["screen_um"] = ANCHOR
    if D == "osteo":
        printed = (
            read("cell_checks/cells.csv", na_values=[""])
            .query("panel=='Epigenetic'")
            .set_index("inchikey")
        )
        x["screen_um"] = x.key.map(printed.dose_uM)
    lo = x.free_peak_min_uM
    hi = x.free_peak_max_uM
    x["multiple"] = x.screen_um / lo.where(lo > 0)
    x["exposure"] = np.select(
        [
            ~x.strict,
            ~x.usable_listing,
            x.screen_um.isna(),
            (lo > 0) & (x.screen_um <= lo),
            (hi > 0) & (x.screen_um <= hi),
            (hi > 0) & (x.screen_um > hi),
        ],
        [
            "identity hold",
            "outside product match",
            "unknown test level",
            "within lower estimate",
            "within upper estimate only",
            "above estimate",
        ],
        default="missing positive estimate",
    )
    x["id"] = x.name + " (" + x.key + ")"
    return x.drop(columns=["smiles", "test"]).sort_values("key")


def summary(u, pool, frac):
    # The ranking is fixed before evaluating the labels.
    records = []
    ranked = {}
    for method, z in u.groupby("rule", sort=True):
        a = z.sort_values("rank")
        if len(a) != u.key.nunique() or not a.key.is_unique:
            raise ValueError("Unbalanced comparison")
        first = a.iloc[:5]
        ten = a.iloc[:10]
        known = a[a.slot.notna()]
        y = known.slot.to_numpy()
        h = int(first.slot.sum())
        missing = int(first.slot.isna().sum())
        ranked[method] = known
        ap = (
            (y * (y.cumsum() / np.arange(1, len(y) + 1))).sum() / y.sum()
            if y.sum()
            else np.nan
        )
        records.append(
            {
                "pool": pool,
                "fraction": frac,
                "rule": method,
                "n": len(a),
                "families": a.family.nunique(),
                "hits_total": int(a.slot.sum()),
                "unknown_total": int(a.slot.isna().sum()),
                "flags_total": int(a.flag.sum()),
                "hits": h,
                "unknown": missing,
                "max_hits": h + missing,
                "hit_families": first[first.slot == 1].family.nunique(),
                "flags": int(first.flag.sum()),
                "hits10": int(ten.slot.sum()),
                "unknown10": int(ten.slot.isna().sum()),
                "flags10": int(ten.flag.sum()),
                "ap": ap,
                "spearman": a.score.corr(a.target, method="spearman")
                if a.score.nunique() > 1 and a.target.nunique() > 1
                else np.nan,
            }
        )
    return pd.DataFrame(records), ranked


def paired(ranked, table, draws=DRAWS):
    group = pd.Index(sorted(table.family.unique()))
    k = len(group)
    rng = np.random.default_rng(SEED)
    methods = [PRIME, *COMPS, MAIN]
    y = ranked[PRIME]
    if y.slot.sum() == 0:
        return []
    seen = set(y.key)
    info = {}
    for name in methods:
        q = ranked[name]
        if seen != set(q.key):
            raise ValueError("Sample drift")
        # Zero-positives contribute only to the denominator. Accumulate at actual hit ranks.
        info[name] = (
            group.get_indexer(q.family),
            np.flatnonzero(q.slot.to_numpy() == 1),
        )
    stats = {key: [] for key in info}
    for start in range(0, draws, 250):
        count = rng.multinomial(k, np.ones(k) / k, size=min(250, draws - start))
        for name, (fam, hits) in info.items():
            w = count[:, fam]
            n = w[:, hits]
            cumul = w.cumsum(axis=1)[:, hits]
            numerator = (n * n.cumsum(axis=1) / np.maximum(1, cumul)).sum(1)
            stats[name].extend(numerator / np.where(n.sum(1) > 0, n.sum(1), np.nan))
    result = []
    for name in methods[1:]:
        change = np.array(stats[PRIME]) - np.array(stats[name])
        lo, hi = np.nanquantile(change, [0.025, 0.975])
        result.append(
            {
                "reference": name,
                "low": lo,
                "high": hi,
                "draws": int(np.isfinite(change).sum()),
            }
        )
    return result


def overlap(u):
    picks = {m: set(a.key) for m, a in u[u["rank"] <= 5].groupby("rule")}
    return pd.DataFrame(
        [
            {
                "left": a,
                "right": b,
                "shared": len(picks[a] & picks[b]),
                "unique_left": "|".join(sorted(picks[a] - picks[b])),
                "unique_right": "|".join(sorted(picks[b] - picks[a])),
            }
            for a, b in itertools.combinations(picks, 2)
        ]
    )


def evaluate(check=False):
    check_sources()
    z = read(HERE / "predictions.csv.gz")
    x = observed()
    emit("outcomes.csv", x, check)
    frame = z.merge(
        x[["key", "slot", "outcome", "flag", "target"]],
        on="key",
        validate="m:1",
        how="left",
    )
    if frame.outcome.isna().any():
        raise ValueError("Unmatched readout")
    main = frame[(frame.pool == "near") & (frame.fraction == 1)].copy()
    picks = {
        m: q.sort_values("rank").id.head(5).tolist() for m, q in main.groupby("rule")
    }
    if picks != json.loads((ROUND / "picks.json").read_text()):
        raise ValueError("Moved selections")
    index = x[x.near][["id", "outcome"]].sort_values("id")
    if set(index.id) != set(main.id):
        raise ValueError("Inconsistent IDs")
    emit(ROUND / "outcomes.csv", index, check)
    emit("overlap.csv", overlap(main), check)
    new = main[~main.previous]
    summaries = []
    if len(new) and new.key.nunique() >= 10:
        summaries.append(summary(new, "other drugs", 1.0)[0])
    within = main[main.key.isin(x[x.usable_listing].key)]
    if within.key.nunique() >= 10:
        summaries.append(summary(within, "listed only", 1.0)[0])
    for (pool, f), t in frame.groupby(["pool", "fraction"]):
        a, r = summary(t, pool, f)
        summaries.append(a)
        if pool == "near" and f == 1:
            results = a.set_index("rule")
            intervals = paired(r, t)
    table = pd.concat(summaries, ignore_index=True)
    for row in intervals:
        row["change"] = results.loc[PRIME, "ap"] - results.loc[row["reference"], "ap"]
    compare = pd.DataFrame(
        intervals, columns=["reference", "draws", "change", "low", "high"]
    )
    emit("intervals.csv", compare, check)
    emit("results.csv", table, check)
    a = results.loc[PRIME]
    metrics = {
        "hit_gain": bool((results.loc[COMPS, "hits"] < a.hits).all()),
        "minimum_hits": bool(a.hits_total >= 5),
        "two_families": bool(a.hit_families >= 2),
        "improved_precision": bool(
            len(intervals) >= 3
            and compare[compare.reference.isin(COMPS)].low.gt(0).sum() == 3
        ),
        "no_more_flags": bool(a["flags"] <= results.loc["Chemistry", "flags"]),
    }
    metrics["follow_up"] = all(metrics.values())
    emit("decision.json", metrics, check)
    q = main[main["rank"] <= 10][["rule", "rank", "score", "key"]].merge(
        x, on="key", validate="m:1"
    )
    emit("slots.csv", q, check)
    old = x[x.usable_listing & x.near]
    rows = []
    for group, test in [
        ("all compounds", x),
        ("confirmed products", x[x.usable_listing]),
        ("open products", x[x.earlier == "Too little data"]),
        ("other compounds", x[~x.previous]),
    ]:
        for pool in ["total", "all", "near", "tight", "exact"]:
            q = test if pool == "total" else test[test[pool]]
            hits = q[q.slot == 1]
            rows.append(
                {
                    "group": group,
                    "pool": pool,
                    "n": len(q),
                    "hits": len(hits),
                    "unresolved": q.slot.isna().sum(),
                    "flags": int(q.flag.sum()),
                    "families": q.family.nunique(),
                    "hit_families": hits.family.nunique(),
                    "in_range": int(q.exposure.eq("within lower estimate").sum()),
                    "in_range_hits": int(
                        hits.exposure.eq("within lower estimate").sum()
                    ),
                }
            )
    emit("counts.csv", pd.DataFrame(rows), check)
    print(
        D,
        "primary",
        a[
            [
                "n",
                "hits_total",
                "unknown_total",
                "flags_total",
                "hits",
                "hits10",
                "flags",
                "ap",
            ]
        ].to_dict(),
        "listed",
        len(old),
    )
    print(
        results.loc[
            [PRIME, *COMPS, MAIN], ["hits", "unknown", "flags", "hits10", "ap"]
        ].round(4)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    evaluate(**vars(p.parse_args()))

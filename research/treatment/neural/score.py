"""Replay the registered external comparison from the measured subset of GSE164788."""

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from enroll import HERE, check_inputs, digest, save
from matrix import dictionary

PICKS = HERE / "../../rounds/2026-12-15-products/picks.json"
PERIOD = "f8074bb5b1d941025a59d4aec37a66ae5d97811e4e20ff59b48d7d875ec6e2a6"
FIELDS = ("direct", "separate", "smaller_offset", "leave_one_out_min", "well_min")


def read(name):
    return pd.read_csv(HERE / name, float_precision="round_trip")


def unit(v):
    x = np.asarray(v, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Undefined correlation")
    return x / norm


def score(x, reference):
    return -(unit(x) @ unit(reference).T)


def quality(counts, meta, axis):
    if (
        counts.shape[1] < 750
        or not counts.index.equals(meta.index)
        or not counts.columns.equals(axis.index)
    ):
        raise ValueError("Check sample or gene link")
    if (
        not counts.index.is_unique
        or not counts.columns.is_unique
        or not np.isfinite(counts).all().all()
    ):
        raise ValueError("Matrix integrity")
    if (
        counts.min().min() < 0
        or not (counts.sum(axis=1) <= meta.total).all()
        or (meta.total < 30000).any()
    ):
        raise ValueError("Check full library size")


def controls(compounds, vehicles, reference):
    if len(compounds) < 3 or len(vehicles) < 6:
        raise ValueError("Insufficient wells")
    x = compounds - vehicles.mean(axis=0)
    y = score(x, reference[0])
    leave = (x.sum(axis=0) - x) / (len(x) - 1)
    loo = score(leave, reference[0])
    direct, pg = score(x.mean(axis=0), reference)
    return (
        {
            "direct": direct,
            "separate": pg,
            "well_min": y.min(),
            "well_max": y.max(),
            "wells_positive": int((y > 0).sum()),
            "leave_one_out_min": loo.min(),
            "leave_one_out_max": loo.max(),
        },
        y,
        loo,
    )


def enumerate_noise(vehicles, ref):
    # Unordered disjoint triplets, compared with the same remaining controls.
    n = len(vehicles)
    if n < 7:
        raise ValueError("Need remaining controls")
    sets = list(combinations(range(n), 3))
    total = vehicles.sum(axis=0)
    triplet = vehicles[np.array(sets)].sum(axis=1)
    masks = np.array([sum(1 << int(i) for i in x) for x in sets])
    a, b = np.nonzero(np.triu((masks[:, None] & masks[None, :]) == 0, k=1))
    ref = unit(ref)
    out = []
    for start in range(0, len(a), 256):
        u, v = triplet[a[start : start + 256]], triplet[b[start : start + 256]]
        rest = (total - u - v) / (n - 6)
        out.extend(np.minimum(-(unit(u / 3 - rest) @ ref), -(unit(v / 3 - rest) @ ref)))
    return np.array(out)


def load():
    samples = read("coverage.csv")
    ids = samples.loc[samples.reason.eq("retained")].set_index("well")
    counts = read("counts.csv.gz").set_index("well")
    reference = dictionary().loc[counts.columns]
    quality(counts, ids, reference)
    if digest(PICKS) != PERIOD:
        raise ValueError("New selection file")
    return samples, ids, counts, reference.to_numpy().T


def measure():
    samples, ids, counts, ref = load()
    cpm = counts.div(ids.total, axis=0) * 1e6
    tables = [np.log2(cpm + p) for p in (1, 0.1)]
    exposure = read("exposure.csv")
    predictions = read("predictions.csv")
    include = set(exposure.drug) | set(
        samples.loc[samples.key.isin(predictions.key), "drug"]
    )
    df = samples[samples.drug.isin(include) & samples.gsm.notna()]
    summary = []
    each = []
    ctrls = {}
    for (plate, drug, dose), g in df.groupby(["plate", "drug", "level_uM"]):
        vs = ids.index[(ids.plate == plate) & (ids.drug == "dmso")]
        xs = g.loc[g.reason.eq("retained"), "well"]
        rec = {
            "plate": plate,
            "drug": drug,
            "level_uM": dose,
            "wells": len(g),
            "usable": len(xs),
            "controls": len(vs),
        }
        if len(xs) >= 3 and len(vs) >= 6:
            packed, values, loo = controls(
                tables[0].loc[xs].to_numpy(), tables[0].loc[vs].to_numpy(), ref
            )
            rec.update(packed)
            x = tables[1].loc[xs].mean(axis=0) - tables[1].loc[vs].mean(axis=0)
            rec["smaller_offset"] = score(x, ref[0])
            for k, v, o in zip(xs, values, loo, strict=True):
                each.append(
                    {
                        "drug": drug,
                        "level_uM": dose,
                        "plate": plate,
                        "well": k,
                        "gsm": ids.at[k, "gsm"],
                        "score": v,
                        "omitted_score": o,
                    }
                )
            ctrls[plate] = tables[0].loc[vs].to_numpy()
        summary.append(rec)
    return pd.DataFrame(summary), pd.DataFrame(each), ctrls, ref


def paired(agg, plate, drug, lo, hi):
    arm = agg[(agg.plate == plate) & (agg.drug == drug)].set_index("level_uM")
    if not arm.index.is_unique:
        raise ValueError("Duplicate level")
    row = {}
    for label, x in (("high", hi), ("low", lo)):
        row[label + "_direct"] = arm.at[x, "direct"] if pd.notna(x) else np.nan
    if pd.notna(row["high_direct"]) and pd.notna(row["low_direct"]):
        if not (0 < lo <= hi / 2):
            raise ValueError("Levels too close")
        for f in FIELDS:
            val = arm.loc[[lo, hi], f]
            if val.isna().any():
                raise ValueError("Missing test")
            row[f + "_min"] = val.min()
            row[f + "_both"] = int(val.min() > 0)
    return row


def exposures(agg, ctrls, ref):
    noise = {}
    results = []
    for r in read("exposure.csv").itertuples(index=False):
        info = paired(agg, r.plate, r.drug, r.low, r.high)
        if "direct_min" in info:
            if r.plate not in noise:
                noise[r.plate] = enumerate_noise(ctrls[r.plate], ref[0])
            sims = noise[r.plate]
            val = info["direct_min"]
            info.update(
                total_splits=len(sims),
                ties=int((sims == val).sum()),
                at_least=int((sims >= val).sum()),
                fraction=float((sims >= val).mean()),
            )
        results.append({**r._asdict(), **info})
    return pd.DataFrame(results)


def top(x, method, n=5):
    if len(x) < n or x[method].isna().any():
        raise ValueError("Inadequate sample")
    return x.sort_values([method, "key"], ascending=[False, True]).head(n)


def benchmark(agg):
    pred = read("predictions.csv")
    methods = list(pred.columns[4:])
    original = json.loads(PICKS.read_text())
    if set(original) != set(methods[:-1]):
        raise ValueError("Unexpected model")
    listed = read("../repurpose/rankings.csv").query("role=='listed'")
    labels = []
    lookup = (
        read("reagents.csv")
        .dropna(subset=["key"])
        .drop_duplicates("key")
        .set_index("key")
        .drug
    )
    for r in pred.itertuples():
        label = lookup.at[r.key]
        (plate,) = agg.loc[agg.drug == label, "plate"].unique()
        labels.append(
            {"key": r.key, "plate": plate, **paired(agg, plate, label, 1.0, 10.0)}
        )
    panel = pred.merge(pd.DataFrame(labels), on="key", validate="1:1")
    x = panel[(panel.role == "listed") & panel.direct_both.notna()].copy()
    summary = []
    sensitivity = []
    for method in methods:
        y = top(x, method)
        selected = original.get(method, [])
        if len(selected) and list(top(listed, method, 10).key) != selected:
            raise ValueError("Original picks drifted")
        seen = x[x.key.isin(selected)]
        row = {
            "method": method,
            "available": len(x),
            "positives": int(x.direct_both.sum()),
            "expected": len(y) * x.direct_both.mean(),
            "picks": "|".join(y.name),
            "first_plate": int(y.plate.eq("DGE1").sum()),
            "second_plate": int(y.plate.eq("DGE2").sum()),
            "original_supported": len(seen) if selected else None,
            "original_both": int(seen.direct_both.sum()) if selected else None,
        }
        for f in FIELDS:
            row[f] = int(y[f + "_both"].sum())
        hits = []
        for family in sorted(x.family.unique()):
            train = x[x.family != family]
            v = top(train, method)
            successes = int(v.direct_both.sum())
            hits.append(successes)
            sensitivity.append(
                {
                    "method": method,
                    "omitted_family": family,
                    "remaining": len(train),
                    "positives": int(train.direct_both.sum()),
                    "picks": "|".join(v.name),
                    "both": successes,
                }
            )
        row.update(omit_min=min(hits), omit_max=max(hits))
        summary.append(row)
    stats = []
    for label, group in [
        ("all listed", x),
        *x.groupby("plate"),
        ("history", panel[panel.role.eq("history") & panel.direct_both.notna()]),
    ]:
        same = np.sign(group.high_direct) == np.sign(group["Earlier measurement"])
        rho = (
            spearmanr(group.high_direct, group["Earlier measurement"]).statistic
            if len(group) > 2
            else None
        )
        stats.append(
            {
                "set": label,
                "n": len(group),
                "same_direction_10": int(same.sum()),
                "rank_correlation": rho,
                "both": int(group.direct_both.sum()),
                "all_wells": int(group.well_min_both.sum()),
            }
        )
    return [
        panel.drop(columns=methods[:-1]),
        pd.DataFrame(summary),
        pd.DataFrame(sensitivity),
        pd.DataFrame(stats),
    ]


def run(check):
    check_inputs()
    agg, each, ctrls, ref = measure()
    pairs = exposures(agg, ctrls, ref)
    frames = benchmark(agg)
    for name, table in zip(
        ["levels", "wells", "pairs", "fixed", "methods", "families", "agreement"],
        [agg, each, pairs, *frames],
        strict=True,
    ):
        save(name + ".csv", table, check)
    print(
        "Levels",
        len(agg),
        "pair checks",
        pairs.direct_both.count(),
        "model checks",
        len(frames[1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)

"""Compare frozen lists against the same eligible drugs and repeat readings."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import CUTOFF as CUT
from common import HERE, STUDY, dump, load, read, sha
from panel import (
    BASE,
    FRESH,
    FULL,
    MEAN,
    MIS,
    NEAR,
    NEW,
    OMIT,
    PRIMARY,
    SUB,
    get_inputs,
)


def inputs():
    lock = load("lock.json")
    if lock["study"] != STUDY:
        raise ValueError("project")
    for file, value in lock["files"].items():
        if sha(HERE / file) != value:
            raise ValueError(file)
    tr, te = get_inputs()
    scores = read("predictions.csv")
    if not te.key.equals(scores.key) or not te.family.equals(scores.family):
        raise ValueError("different keys")
    old = read("../lower_dose/inputs.csv")
    ranks = load("orders.json")
    forecasts = scores.iloc[:, 3:]
    if len(ranks) != forecasts.shape[1] + 33:
        raise ValueError("model count")
    for method, order in ranks.items():
        value = old[method[9:]] if method.startswith("Original ") else forecasts[method]
        if list(te.key.iloc[np.argsort(-value.to_numpy(), kind="stable")]) != order:
            raise ValueError(method)
    labels = (
        read("../shared_tests/measurements.csv")
        .query("level_uM==10 and plates>=2")
        .copy()
    )
    col = [
        "key",
        "plates",
        "cut",
        "first",
        "others",
        "all",
        "repeat",
        "strict",
        "pg_repeat",
        "growth",
    ]
    t = te.merge(labels[col], on="key", validate="1:1")
    if (
        not te.key.equals(t.key)
        or len(labels) != len(t)
        or not t.cut.eq(CUT).all()
        or t.repeat.isna().any()
    ):
        raise ValueError("cohort")
    if not t.repeat.eq(t["first"].gt(CUT) & t.others.gt(CUT)).all():
        raise ValueError("repeat rule")
    if set(t.family) & set(tr.family) or set(t.key) & set(tr.key):
        raise ValueError("families")
    controls = read("../shared_tests/methods.csv")
    compare = controls[controls.scope.eq("10 µM")].set_index("method")["pass"]
    for k in compare.index:
        if t[t.key.isin(ranks["Original " + k][:10])].repeat.sum() != compare[k]:
            raise ValueError("baseline disagreement " + k)
    t = t.merge(
        read("coverage.csv")[
            [
                "key",
                "incomplete",
                "all_checks",
                "directional_stable",
                "multiple",
                "binding",
            ]
        ],
        on="key",
        validate="1:1",
    )
    t["proxy"] = t[NEW[0]].notna()
    t["named"] = t["count"].gt(0)
    t["passed_clear"] = t.repeat.eq(1) & t.growth.eq("clear")
    t["passed_warning"] = t.repeat.eq(1) & t.growth.eq("warning")
    t["passed_missing"] = t.repeat.eq(1) & t.growth.eq("unknown")
    return t, forecasts, ranks


def bags(family, n=10000):
    keys, ids = np.unique(family, return_inverse=True)
    # Independent family draws. Keep the same draws across every pair.
    return np.random.default_rng(38911).multinomial(
        len(keys), np.full(len(keys), 1.0 / len(keys)), size=n
    )[:, ids]


def band(delta, draws, average):
    samples = draws @ np.asarray(delta, dtype=np.float64)
    if average:
        samples /= draws.sum(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(np.mean(delta) if average else np.sum(delta)), float(low), float(high)


def error(pred, target):
    diff = pred - target
    return {
        "mse": float(np.mean(diff**2)),
        "mae": float(np.mean(abs(diff))),
        "rank": float(spearmanr(pred, target).statistic)
        if np.ptp(pred) > 1e-14 and len(target) > 2
        else None,
    }


def result(g, t, top, name):
    idx = pd.Index(t.key).get_indexer(top)
    if len(idx) != 10 or min(idx) < 0 or len(set(top)) != 10:
        raise ValueError("top ten")
    a = t.iloc[idx]
    return {
        "group": g,
        "method": name,
        "drugs": len(t),
        "families": t.family.nunique(),
        "all_repeats": int(t.repeat.sum()),
        "all_clear": int(t.passed_clear.sum()),
        "top_families": a.family.nunique(),
        "annotated": int(a.named.sum()),
        "proxy": int(a.proxy.sum()),
        "incomplete": int(a.incomplete.sum()),
        "mean": float(a["all"].mean()),
        "average_hits": int(a["all"].gt(CUT).sum()),
        "repeats": int(a.repeat.sum()),
        "strict": int(a.strict.sum()),
        "generated": int(a.pg_repeat.sum()),
        "clear": int(a.passed_clear.sum()),
        "warning": int(a.passed_warning.sum()),
        "unknown": int(a.passed_missing.sum()),
        "warnings": int(a.growth.eq("warning").sum()),
        "missing": int(a.growth.eq("unknown").sum()),
        "repeat_drugs": "|".join(a.name[a.repeat.eq(1)]),
        "ten": "|".join(a.name),
    }


def full(names, prefix):
    return [
        m for m in names if m.startswith(prefix) and "300" not in m and "750" not in m
    ]


def paired(names, method, tag):
    return next(
        (
            m
            for m in full(names, tag)
            if m.endswith(" repeat") == method.endswith(" repeat")
        ),
        None,
    )


def evaluate(t, pred, orders):
    picks = load("picks.json")
    masks = {"all": t.key.notna(), "with proxy": t.proxy, "unseen targets": t.unseen}
    metrics = []
    comparisons = []
    for g, mask in masks.items():
        if mask.sum() < 10:
            if g in picks:
                raise ValueError(g)
            continue
        box = t[mask]
        use = set(box.key)
        if set(picks[g]) != set(orders):
            raise ValueError("methods")
        y = box["all"].to_numpy()
        rep = box.repeat.to_numpy()
        draws = bags(box.family)
        held = pred[mask]
        errs = (held - y[:, None]) ** 2
        rows = {}
        h = {}
        for name, order in orders.items():
            top = [k for k in order if k in use][:10]
            if top != picks[g][name]:
                raise ValueError("moved picks")
            r = result(g, box, top, name)
            if name in pred:
                r.update(error(held[name].to_numpy(), y))
            rows[name] = r
            h[name] = box.key.isin(top).to_numpy() * rep
        metrics.extend(rows.values())
        best = max(
            (m for m in rows if m.startswith("Original ")),
            key=lambda m: rows[m]["repeats"],
        )
        for m in [FULL, *full(rows, PRIMARY)]:
            baselines = [
                BASE,
                MIS,
                MEAN,
                NEAR,
                best,
                "Original ParticleGAN",
                "Original ParticleGAN repeat",
            ]
            if m != FULL:
                baselines.extend(
                    [
                        FULL,
                        m.replace(PRIMARY, SUB),
                        m.replace(PRIMARY, OMIT),
                        paired(rows, m, FRESH),
                    ]
                )
            for b in dict.fromkeys(baselines):
                if b is None:
                    continue
                delta, lo, hi = band(h[m] - h[b], draws, False)
                r = {
                    "group": g,
                    "method": m,
                    "reference": b,
                    "overlap": len(set(picks[g][m]) & set(picks[g][b])),
                    "difference": int(delta),
                    "lower": lo,
                    "upper": hi,
                    "strongest": int(b == best),
                    "only_here": "|".join(box.name[(h[m] - h[b]) > 0]),
                    "only_there": "|".join(box.name[(h[m] - h[b]) < 0]),
                }
                if b in pred:
                    dv, l, hv = band(errs[b] - errs[m], draws, True)
                    r.update(error_reduction=dv, error_low=l, error_high=hv)
                comparisons.append(r)
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def ancillary(t, check):
    y = t["all"].to_numpy()
    perm = read("shuffled.csv.gz")
    if not perm.key.equals(t.key) or len(perm.columns) != 201:
        raise ValueError("permutation set")
    out = []
    for name in perm.columns[1:]:
        estimate = perm[name].to_numpy()
        top = list(t.key.iloc[np.argsort(-estimate, kind="stable")][:10])
        row = result("shuffle", t, top, name)
        out.append(
            {k: row[k] for k in ["method", "repeats", "clear", "ten"]}
            | error(estimate, y)
        )
    frame = pd.DataFrame(out)
    dump("negative.csv", frame, check)
    rows = []
    for (method, p), df in read("learning.csv.gz").groupby(["method", "percent"]):
        if list(df.key) != list(t.key):
            raise ValueError("learning identities")
        rows.append(
            dict(
                method=method,
                percent=p,
                train=int(df.drugs.iat[0]),
                families=int(df.families.iat[0]),
                **error(df.forecast.to_numpy(), y),
            )
        )
    dump("curve.csv", pd.DataFrame(rows), check)
    return frame


def summarize(t, metrics, contrasts, perm):
    primary = metrics[metrics.group.eq("all")].set_index("method")
    contrasts = contrasts[contrasts.group.eq("all")]
    good = primary.loc[FULL]
    runs = {}
    for k in full(primary.index, PRIMARY):
        r = primary.loc[k]
        h = contrasts[contrasts.method.eq(k)].set_index("reference")
        b = paired(primary.index, k, FRESH)
        use = [
            FULL,
            k.replace(PRIMARY, SUB),
            k.replace(PRIMARY, OMIT),
            b,
            h.index[h.strongest == 1][0],
        ]
        win = b is not None and bool(h.loc[use, "lower"].gt(0).all())
        runs[k] = {
            "repeats": int(r.repeats),
            "clear": int(r.clear),
            "warning": int(r.warning),
            "unknown": int(r.unknown),
            "shared": int(h.loc[use[1], "overlap"]),
            "omitted": int(h.loc[use[2], "overlap"]),
            "before": int(primary.loc[b, "repeats"]) if b else None,
            "beats": win,
        }
    return {
        "study": STUDY,
        "total": len(t),
        "hits": int(t.repeat.sum()),
        "warnings": int(t.passed_warning.sum()),
        "clear": int(t.passed_clear.sum()),
        "unknown": int(t.passed_missing.sum()),
        "orders": len(primary),
        "original_best": int(
            primary.loc[primary.index.str.startswith("Original "), "repeats"].max()
        ),
        "ridge": int(good.repeats),
        "base": int(primary.loc[BASE, "repeats"]),
        "masked": int(primary.loc[MIS, "repeats"]),
        "shuffled_at_least": int(perm.repeats.ge(good.repeats).sum()),
        "shuffled_less_error": int(perm.mse.le(good.mse).sum()),
        "runs": runs,
        "adopt": len(runs) == 2 and all(k["beats"] for k in runs.values()),
    }


def run(check):
    t, p, orders = inputs()
    m, c = evaluate(t, p, orders)
    out = ancillary(t, check)
    dump("performance.csv", m, check)
    dump("contrasts.csv", c, check)
    dump(
        "evidence.csv",
        t.drop(
            columns=list(
                t.columns[
                    t.columns.get_loc("Fingerprint") : t.columns.get_loc(
                        "Protein measured"
                    )
                ]
            )
        ),
        check,
    )
    a = summarize(t, m, c, out)
    dump("summary.json", a, check)
    print(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

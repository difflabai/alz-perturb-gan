"""Unmask the external aggregate after the complete prediction orders have been fixed."""

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fit import COPY, MEAN, PRIMARY, RIDGE, SUB
from source_panel import CUT, HERE, STUDY, e, emit, read


def inputs():
    lock = json.loads((HERE / "lock.json").read_text())
    if lock["study"] != STUDY or lock["threshold"] != CUT:
        raise ValueError("different project")
    for path, sha in lock["files"].items():
        if e.digest(HERE / path) != sha:
            raise ValueError(path)
    order = json.loads((HERE / "orders.json").read_text())
    forecast = read("predictions.csv")
    band = read("intervals.csv")
    scores = read("../shared_tests/measurements.csv")
    current = read("../parent_levels/current.csv")
    revised = read("../active_parent/decisions.csv")
    if scores.duplicated(["key", "level_uM"]).any():
        raise ValueError("duplicate")

    def views(s, prefix):
        return s.drop(columns="name").rename(
            columns={k: prefix + k for k in s if k not in ("name", "key")}
        )

    high = views(scores[scores.level_uM.eq(10)], "h_")
    low = views(scores[scores.level_uM.between(0.8, 1.25)], "l_")
    table = band.merge(high, on="key", validate="1:1").merge(
        low,
        how="left",
        left_on=["key", "low_uM"],
        right_on=["key", "l_level_uM"],
        validate="1:1",
    )
    if not table.key.equals(band.key) or not table.direct.equals(table.h_all):
        raise ValueError("different high results")
    if (
        not table.l_all.notna().equals(band.low_plates.gt(0))
        or not table.l_plates.fillna(0).eq(table.low_plates).all()
    ):
        raise ValueError("different lower results")
    table = table.merge(
        current[["key", "result", "gap", "free_peak_min_uM", "free_peak_max_uM"]],
        on="key",
        validate="1:1",
    )
    recent = revised[["key", "min_free", "max_free"]].copy()
    table = table.merge(recent, on="key", how="left", validate="1:1")
    table["revised"] = table.key.isin(recent.key)
    table["free"] = table["min_free"].where(table.revised, table.free_peak_min_uM)
    table["permissive"] = table["max_free"].where(table.revised, table.free_peak_max_uM)
    table["incomplete"] = table.result == "Too little data"
    table["tested"] = table.low_plates.gt(0)
    table["required"] = table.low_uM.fillna(1.0)
    table["fits"] = table.required.le(table.free).astype(int).where(table.free.notna())
    table["fits_high"] = (
        table.required.le(table.permissive).astype(int).where(table.permissive.notna())
    )
    table["early_pass"] = table.direct.gt(CUT)
    table["projection"] = (
        table.incomplete & ~table.tested & table.fits.eq(1) & table.below.eq(1)
    ).astype(int)
    table["known"] = table.tested.astype(int)
    fields = [
        "key",
        "name",
        "family",
        "high_plates",
        "low_uM",
        "low_plates",
        "h_all",
        "h_growth",
        "l_all",
        "l_first",
        "l_others",
        "l_repeat",
        "l_growth",
        "result",
        "gap",
        "revised",
        "free",
        "permissive",
        "required",
        "fits",
        "fits_high",
        "predicted",
        "low",
        "high",
        "above",
        "below",
        "projection",
        "known",
    ]
    held = table[table.tested].reset_index(drop=True).copy()
    if (
        len(held) != lock["test"]
        or (held.l_cut != CUT).any()
        or (held.h_cut != CUT).any()
    ):
        raise ValueError("wrong test")
    for name, keys in order.items():
        if sorted(keys) != sorted(held.key):
            raise ValueError("different ranking universe " + name)
    if not set(forecast.columns[3:]) <= set(order):
        raise ValueError("missing order")
    if not set(held.key).isdisjoint(set(read("train.csv").key)):
        raise ValueError("training drugs")
    measured = (
        forecast.set_index("key")
        .loc[held.key]
        .drop(columns=["family", "name"])
        .reset_index(drop=True)
    )
    for k in measured:
        expected = list(
            held.key.iloc[np.argsort(-measured[k].to_numpy(), kind="stable")]
        )
        if expected != order[k]:
            raise ValueError(k)
    return lock, order, measured, table, fields, held


def family_counts(families, n=10000, seed=18016):
    idx, codes = np.unique(np.asarray(families), return_inverse=True)
    weight = np.random.default_rng(seed).multinomial(
        len(idx), np.full(len(idx), 1 / len(idx)), size=n
    )
    arr = weight[:, codes].astype(float)
    return arr / arr.sum(axis=1, keepdims=True)


def rho(x, y):
    return (
        None
        if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0
        else float(spearmanr(x, y).statistic)
    )


def interval(v, w):
    x = w @ np.asarray(v)
    low, high = np.quantile(x, [0.025, 0.975])
    return float(np.mean(v)), float(low), float(high)


def error(pred, target):
    delta = pred - target
    return {
        "mse": np.mean(delta**2),
        "mae": np.mean(abs(delta)),
        "bias": np.mean(delta),
        "rank": rho(pred, target),
    }


def plate_info(held):
    def other(x):
        return set(x.split("|"))

    def all_plates(r, tag):
        return {getattr(r, tag + "first_plate")} | other(
            getattr(r, tag + "other_plates")
        )

    par = held.copy()
    par["shared"] = [
        len(all_plates(r, "h_") & all_plates(r, "l_")) for r in par.itertuples()
    ]
    par["early_distinct"] = [
        r.h_first_plate not in other(r.l_other_plates) for r in par.itertuples()
    ]
    par["reverse_distinct"] = [
        r.l_first_plate not in other(r.h_other_plates) for r in par.itertuples()
    ]
    corr = []
    for what, feature, outcome, selector in [
        ("Aggregate high to aggregate low", "h_all", "l_all", par.shared.ge(0)),
        (
            "Same level, lower first to lower rest",
            "l_first",
            "l_others",
            par.shared.ge(0),
        ),
        (
            "Same level, higher first to higher rest",
            "h_first",
            "h_others",
            par.shared.ge(0),
        ),
        ("Higher first to lower rest", "h_first", "l_others", par.shared.ge(0)),
        (
            "Higher first to lower rest, disjoint",
            "h_first",
            "l_others",
            par.early_distinct,
        ),
        (
            "Higher rest to lower first, disjoint",
            "h_others",
            "l_first",
            par.reverse_distinct,
        ),
        ("Separate plates for entire levels", "h_all", "l_all", par.shared.eq(0)),
        ("Lower level within exposure estimate", "h_all", "l_all", par.fits.eq(1)),
        ("Missing earlier data", "h_all", "l_all", par.incomplete),
    ]:
        t = par[selector]
        a = t[feature].to_numpy()
        b = t[outcome].to_numpy()
        corr.append(
            dict(
                test=what,
                n=len(t),
                families=t.family.nunique(),
                exact_plate_overlap=int(t.shared.gt(0).sum()),
                positive=int((b > CUT).sum()),
                matched=int(((a > CUT) & (b > CUT)).sum()),
                **(error(a, b) if len(t) else {}),
            )
        )
    return par, pd.DataFrame(corr)


def counts(t, mask, what, y, rep):
    return {
        "question": what,
        "drugs": len(t),
        "families": t.family.nunique(),
        "skipped": int(mask.sum()),
        "would_measure": int((~mask).sum()),
        "hits": int(y.sum()),
        "lost_hits": int((mask & y).sum()),
        "repeats": int(rep.sum()),
        "lost_repeats": int((mask & rep).sum()),
        "retained_hits": int((~mask & y).sum()),
        "unneeded": int((~mask & ~y).sum()),
    }


def compare(lock, order, pred, t):
    y = t.l_all.to_numpy()
    family = t.family
    weights = family_counts(family)
    bench = lock["reference"]
    loss = (pred - y[:, None]) ** 2
    diff = []
    for k in pred:
        for ctrl in dict.fromkeys([MEAN, COPY, bench, RIDGE, k.replace(PRIMARY, SUB)]):
            if k == ctrl:
                continue
            d, lo, hi = interval((loss[ctrl] - loss[k]).to_numpy(), weights)
            diff.append(
                {
                    "method": k,
                    "baseline": ctrl,
                    "mse_reduction": d,
                    "low": lo,
                    "high": hi,
                    "better": int(lo > 0),
                }
            )
    scores = []
    for method, ordered in order.items():
        top = t.set_index("key").loc[ordered]
        small = top.head(10)
        large = top.head(math.ceil(len(t) / 4))
        score = error(pred[method].to_numpy(), y) if method in pred else {}
        scores.append(
            dict(
                method=method,
                n=len(top),
                **score,
                top_ten_mean=small.l_all.mean(),
                top_ten_hits=int(small.l_mean.sum()),
                top_ten_repeats=int(small.l_repeat.sum()),
                quarter=len(large),
                quarter_hits=int(large.l_mean.sum()),
                quarter_repeats=int(large.l_repeat.sum()),
                quarter_clear=int(
                    (large.l_repeat.eq(1) & large.l_growth.eq("clear")).sum()
                ),
                top_ten_drugs="|".join(small.name),
            )
        )
    return pd.DataFrame(scores), pd.DataFrame(diff)


def run(check):
    lock, order, forecasts, all_drugs, fields, t = inputs()
    data = all_drugs[fields].copy()
    data["missed_average"] = data.below.eq(1) & data.l_all.gt(CUT)
    emit("cases.csv", data, check)
    t, plates = plate_info(t)
    emit("plates.csv", plates, check)
    emit(
        "matches.csv",
        t[
            [
                "key",
                "name",
                "family",
                "high_plates",
                "low_uM",
                "low_plates",
                "h_first_plate",
                "h_other_plates",
                "l_first_plate",
                "l_other_plates",
                "shared",
                "early_distinct",
                "reverse_distinct",
                "h_first",
                "h_others",
                "h_all",
                "l_first",
                "l_others",
                "l_all",
                "h_mean",
                "h_repeat",
                "l_mean",
                "l_repeat",
                "l_strict",
                "h_growth",
                "l_growth",
                "free",
                "permissive",
                "fits",
                "low",
                "high",
                "below",
            ]
        ],
        check,
    )
    perf, contrasts = compare(lock, order, forecasts, t)
    emit("performance.csv", perf, check)
    emit("contrasts.csv", contrasts, check)
    residuals = []
    for (p, k), g in read("learning.csv.gz").groupby(["percent", "method"]):
        x = t.merge(g, on="key", validate="1:1")
        if len(x) != len(t):
            raise ValueError("learning cohort")
        residuals.append(
            dict(
                percent=p,
                model=k,
                train=int(x.drugs.iat[0]),
                train_families=int(x.families.iat[0]),
                test=len(t),
                **error(x.forecast, x.l_all),
            )
        )
    emit("curve.csv", pd.DataFrame(residuals), check)
    audit = []
    for name, sel in [
        ("all", t.h_all.notna()),
        ("in range", t.fits.eq(1)),
        ("incomplete", t.incomplete),
        ("disjoint", t.shared.eq(0)),
    ]:
        part = t.loc[sel]
        for cut in dict.fromkeys([CUT, lock["alternative"]]):
            y = part.l_all.gt(cut)
            rep = part.l_first.gt(cut) & part.l_others.gt(cut)
            for what, mask in [
                ("High below threshold", part.h_all.le(CUT)),
                ("Upper bound below threshold", part.high.le(cut)),
                ("High does not repeat", part.h_repeat.eq(0)),
            ]:
                audit.append(
                    dict(group=name, cutoff=cut, **counts(part, mask, what, y, rep))
                )
    emit("screening.csv", pd.DataFrame(audit), check)
    if (
        not t.l_mean.eq(t.l_all.gt(CUT)).all()
        or not t.l_repeat.eq(t.l_first.gt(CUT) & t.l_others.gt(CUT)).all()
    ):
        raise ValueError("repeat rule")
    covered = t.l_all.between(t.low, t.high)
    units = covered.groupby(t.family).all()
    higher = all_drugs[~all_drugs.tested & all_drugs.incomplete]
    below = t.below.eq(1)
    low_seen = t.l_mean.eq(1)
    repeated = t.l_repeat.eq(1)
    missed = low_seen & below
    primaries = [
        k
        for k in forecasts
        if k.startswith(PRIMARY) and "300" not in k and "750" not in k
    ]
    extra = {}
    for k in primaries:
        swap = k.replace(PRIMARY, SUB)
        d = contrasts[
            (contrasts.method == k) & contrasts.baseline.isin([lock["reference"], swap])
        ]
        if len(d) != 2:
            raise ValueError("decision contrasts")
        extra[k] = {
            "better": bool(d.better.all()),
            "shared": len(set(order[k][:10]) & set(order[swap][:10])),
            "repeats": int(perf.loc[perf.method.eq(k), "top_ten_repeats"].iat[0]),
        }
    win = len(extra) == 2 and all(r["better"] for r in extra.values())
    result = {
        "study": STUDY,
        "train": lock["training"],
        "all": lock["eligible"],
        "measured": len(t),
        "families": len(units),
        "covered": int(covered.sum()),
        "full_families": int(units.sum()),
        "covered_rate": float(units.mean()),
        "repeats": int(repeated.sum()),
        "hits": int(low_seen.sum()),
        "high": int(t.h_mean.sum()),
        "both": int((t.h_mean.eq(1) & low_seen).sum()),
        "missed": list(t.name[missed]),
        "missed_by_high": list(t.name[low_seen & t.h_mean.eq(0)]),
        "skipped": int(below.sum()),
        "lost_repeats": int((below & repeated).sum()),
        "repeat_names": list(t.name[repeated]),
        "estimated": int(t.fits.eq(1).sum()),
        "plausible_repeats": int((t.fits.eq(1) & repeated).sum()),
        "incomplete": int(t.incomplete.sum()),
        "no_level": len(higher),
        "missing_below": int(higher.below.sum()),
        "missing_fit": int(higher.fits.eq(1).sum()),
        "projected": int(higher.projection.sum()),
        "unknown_peak": int(higher.free.isna().sum()),
        "plate_overlap": int(t.shared.gt(0).sum()),
        "disjoint": int(t.early_distinct.sum()),
        "particle": extra,
        "adopt": win,
    }
    e.public(HERE / "summary.json", result, check)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

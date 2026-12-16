"""External assessment of locked PRISM models at the same observed levels."""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from archive_io import check_lock, emit, read, study
from bridge import roster
from summarize import VARIANTS

PG = "ParticleGAN repeat"
RAW = ["Highest level", "Lowest PRISM median"]
CONTROL = [
    "Concentration",
    "Curve",
    "Median",
    "Best component",
    "Stack",
    "Stack without generated",
]
MAIN = [
    PG,
    "Reordered diagnostic",
    "CellGemma generated",
    "CellGemma measured",
    "Uniform",
    "Stack",
    "Curve",
    "Concentration",
    "Median",
    "Best component",
    "Stack without generated",
    "Random search repeat",
    "Gaussian search repeat",
]
SIZES = [25, 50, 75, 100]
BASIC = ["key", "name", "family", "level", "prism_level", "prism_median", "fold"]


def inventory():
    """A chemical parent and its blood limits appear only once."""
    import os
    from pathlib import Path

    groups = []
    for study_id, var in [("copd", "LUNG"), ("osteo", "BONE"), ("alz", "NEURON")]:
        t = read(
            Path(os.environ[var]).resolve()
            / "research/treatment/parent_levels/current.csv"
        )
        g = t.loc[
            (t.gap != "material"),
            ["key", "name", "free_peak_min_uM", "free_peak_max_uM"],
        ]
        groups.append(g.assign(site=study_id))
    group = pd.concat(groups, ignore_index=True)
    u = group.drop(columns="site").drop_duplicates()
    if len(u) != group.key.nunique() or group.duplicated(["key", "site"]).any():
        raise ValueError("discordant references")
    return u.sort_values("key").merge(
        group.groupby("key").site.agg("|".join).rename("cohorts"),
        on="key",
        validate="1:1",
    )


def anchor(pred, c, b):
    z = pred.merge(
        c[["key", "name", "free_peak_min_uM", "free_peak_max_uM", "cohorts"]],
        on=["key", "name"],
        validate="m:1",
        how="left",
    )
    if z.cohorts.isna().any():
        raise ValueError("unverified parent")
    z["within"] = z.free_peak_min_uM.gt(0) & z[["level", "prism_level"]].max(axis=1).le(
        z.free_peak_min_uM
    )
    z["local"] = z.key.isin(b.loc[b.material, "key"])
    if (
        z.duplicated(["key", "prism_level"]).any()
        or z.duplicated(["key", "level"]).any()
    ):
        raise ValueError("reused concentration")
    if z.fold.gt(2).any() or z.prism_median.lt(80).any():
        raise ValueError("incorrect test")
    return z


def label(frame, ref):
    fields = [
        "key",
        "level",
        "lines",
        "eligible",
        "low20",
        "activity",
        "flag10",
        "flag20",
        "flag30",
        "majority",
        "mixed",
    ]
    f = frame.merge(ref[fields], on=["key", "level"], how="left", validate="1:1")
    f["available"] = f.eligible.eq(True)
    return f


def errors(t, w, method, y):
    p = t[method].to_numpy()
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("invalid score")
    er = (p - y) ** 2
    return np.average(er, weights=w), er


def weights(t):
    return 1 / t.groupby("key").key.transform("size").to_numpy()


def paired(t, w, errs, meta):
    import itertools

    ids, families = pd.factorize(t.family, sort=True)
    n = len(families)
    if n < 2:
        return []
    counts = np.random.default_rng(16012).multinomial(n, np.full(n, 1 / n), size=2000)
    denom = counts @ np.bincount(ids, weights=w)
    rows = []
    for left, right in itertools.product(MAIN, CONTROL):
        if left == right:
            continue
        difference = errs[left] - errs[right]
        delta = counts @ np.bincount(ids, weights=w * difference) / denom
        lo, hi = np.quantile(delta, [0.025, 0.975])
        rows.append(
            dict(
                **meta,
                method=left,
                comparison=right,
                brier_difference=np.average(difference, weights=w),
                lower=lo,
                upper=hi,
            )
        )
    return rows


def assess(df, methods, info, collect_picks=False, intervals=False):
    t = df[df.available].copy()
    yname = info["endpoint"]
    if not len(t):
        return [], [], []
    t["warning"] = t[yname].astype(bool)
    y = t.warning.to_numpy(dtype=float)
    t[RAW[0]] = t.level
    t[RAW[1]] = -t.prism_median
    w = weights(t)
    candidates = (
        df.sort_values(["key", "level"]).drop_duplicates("key", keep="last").copy()
    )
    candidates["warning"] = candidates[yname].where(candidates.available)
    candidates[RAW[0]] = candidates.level
    candidates[RAW[1]] = -candidates.prism_median
    if candidates.loc[candidates.available, "warning"].isna().any():
        raise ValueError("missing label for an available test")
    count = t.key.nunique()
    meta = dict(
        **info,
        queried=len(df),
        levels=len(t),
        parents=count,
        families=t.family.nunique(),
        missing=len(df) - len(t),
        alerts=int(y.sum()),
        affected=t.loc[t.warning, "key"].nunique(),
        frequency=np.average(y, weights=w),
        top_pool=len(candidates),
        top_pool_checked=candidates.available.sum(),
        top_pool_warnings=candidates.warning.sum(),
    )
    outcomes = []
    picks = []
    errs = {}
    for method in [*methods, *RAW]:
        a = None
        if method not in RAW:
            a, errs[method] = errors(t, w, method, y)
        ap = (
            average_precision_score(y, t[method], sample_weight=w)
            if len(set(y)) == 2
            else None
        )
        top = candidates.sort_values([method, "key"], ascending=[False, True]).head(10)
        if collect_picks:
            for i, r in enumerate(top.to_dict("records"), 1):
                picks.append(
                    dict(
                        **info,
                        method=method,
                        rank=i,
                        score=r[method],
                        **{
                            k: r[k]
                            for k in [
                                *BASIC,
                                "activity",
                                "lines",
                                "low20",
                                "available",
                                "warning",
                                "within",
                            ]
                        },
                    )
                )
        outcomes.append(
            dict(
                **meta,
                method=method,
                brier=a,
                average_precision=ap,
                top=len(top),
                checked=top.available.sum(),
                hits=top.warning.sum(),
            )
        )
    return outcomes, picks, paired(t, w, errs, meta) if intervals else []


def run(check):
    check_lock()
    inv = read("cohorts.csv")
    local = roster()
    panel = read("panel.csv.gz")
    marks = []
    scores = []
    choices = []
    uncertainty = []
    for frac in SIZES:
        table = read(f"predictions_{frac}.csv.gz")
        methods = read(f"../growth_transfer/weights_{frac}.csv").method.tolist()
        z = anchor(table, inv, local)
        if frac == 25:
            base = z[BASIC]
        else:
            pd.testing.assert_frame_equal(base, z[BASIC], check_exact=True)
        for version in VARIANTS if frac == 100 else ["all"]:
            f = label(z, panel[panel.version == version])
            if frac == 100:
                marks.append(
                    f[
                        [
                            *BASIC,
                            "cohorts",
                            "within",
                            "local",
                            "available",
                            "lines",
                            "activity",
                            "low20",
                            "flag10",
                            "flag20",
                            "flag30",
                            "majority",
                        ]
                    ].assign(version=version)
                )
            for disease, scope in [
                ("joint", "all"),
                ("joint", "blood"),
                (study(), "all"),
                (study(), "blood"),
            ]:
                sub = f if disease == "joint" else f[f.local]
                if scope == "blood":
                    sub = sub[sub.within]
                targets = (
                    ["flag20", "flag10", "flag30", "majority"]
                    if version == "all" and frac == 100
                    else ["flag20"]
                )
                for flag in targets:
                    meta = {
                        "study": disease,
                        "scope": scope,
                        "version": version,
                        "fraction": frac,
                        "endpoint": flag,
                    }
                    full = frac == 100 and flag == "flag20" and version == "all"
                    vals, picks, ci = assess(
                        sub, methods if version == "all" else MAIN, meta, full, full
                    )
                    scores += vals
                    choices += picks
                    uncertainty += ci
    es = pd.DataFrame(scores)
    emit("scores.csv.gz", es, check)
    chosen = pd.DataFrame(choices)
    frozen = read("frozen_choices.csv.gz")
    pd.testing.assert_frame_equal(
        frozen, chosen[frozen.columns], check_exact=True, check_dtype=False
    )
    emit("choices.csv.gz", chosen, check)
    emit("comparisons.csv.gz", pd.concat(marks, ignore_index=True), check)
    emit("paired.csv", pd.DataFrame(uncertainty), check)
    selected = es[
        (es.fraction == 100) & (es.endpoint == "flag20") & (es.version == "all")
    ]
    emit("methods.csv", selected, check)
    print(
        selected[selected.method == PG][
            [
                "study",
                "scope",
                "levels",
                "parents",
                "alerts",
                "affected",
                "brier",
                "hits",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--cohorts", action="store_true")
    a = ap.parse_args()
    if a.cohorts:
        emit("cohorts.csv", inventory(), not a.write)
    else:
        run(not a.write)

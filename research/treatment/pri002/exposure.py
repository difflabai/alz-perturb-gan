"""Can early blood measurements forecast the proposed marker or either memory outcome?"""

import argparse
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from clinical import read, save, workbook
from effects import holm

HOURS = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
NAMES = ["Aβ oligomers", "WL learn", "WL Recall", "CDR-SB"]
PAPER = {
    1: [0.0, 3.1, 3.5, 2.6, 1.9, 4.46, 9.98],
    28: [2.0, 12.5, 8.4, 6.1, 4.6, 12.6, 26.8],
}


def crosswalk(folder):
    a, b = workbook(folder, 4), workbook(folder, 5)
    blood = np.asarray(list(a["Figure1 - PRI-002 plasma level"].values)[5:], object)
    slopes = np.asarray(list(a["Figure3_correlation"].values)[1:], float)
    repeats = np.asarray(list(b["Table S8"].values)[3:], object)
    csf = list(a["Table 3"].values)
    a.close()
    b.close()
    assert csf[1][9].strip() == "Aβ42 oligomers [fM]"
    assert tuple(csf[2][9:11]) == ("Day 1", "Day 28")
    t = np.asarray(csf[3:12], object)
    base = read(folder)[0].xs("PRI-002", level="arm").copy()
    subject = blood[:, 0].astype(int)
    assert len(set(subject)) == len(subject) == 9
    assert set(base.index) == set(subject) == set(t[:, 0])
    base = base.loc[subject]
    baseline = pd.DataFrame(t[:, 9:11].astype(float), index=t[:, 0].astype(int)).loc[
        subject
    ]
    measures = {NAMES[0]: baseline.values}
    for k in NAMES[1:]:
        measures[k] = base[k][[1, 56]].values
    levels = {}
    matching = []
    ambiguous = np.zeros(len(subject), bool)
    for day, start, j in [(1, 1, 1), (28, 6, 10)]:
        primary = blood[:, start : start + 5].astype(float)
        backup = repeats[:, j + 1 : j + 6].astype(float)
        pairs = np.all(
            np.isclose(
                primary[:, None, :],
                backup[None, :, :],
                equal_nan=True,
                atol=1e-10,
                rtol=0.0,
            ),
            axis=2,
        )
        assert (pairs.sum(axis=1) == 1).all() and (pairs.sum(axis=0) == 1).all()
        codes = repeats[pairs.argmax(axis=1), j].astype(int)
        duplicated = pd.Index(codes).duplicated(keep=False)
        ambiguous |= duplicated | (subject != codes)
        good = np.isfinite(primary).all(axis=1)
        assert np.isnan(primary[~good]).all() and good.sum() == (9 if day == 1 else 8)
        levels[day] = primary
        matching.append(
            {
                "day": day,
                "unique_fig1": len(set(subject)),
                "unique_S8": len(set(codes)),
                "exact_row_matches": int(pairs.sum()),
                "complete_matches": int(good.sum()),
                "different_codes": int((codes != subject).sum()),
                "ambiguous_or_duplicated": int(ambiguous.sum()),
            }
        )
    return levels, measures, slopes, pd.DataFrame(matching), ~ambiguous


def summaries(x):
    return {
        **{f"{t:g}h": v for t, v in zip(HOURS, x.T, strict=True)},
        "peak": x.max(axis=1),
        "area": np.trapz(x, HOURS, axis=1),
    }


def describe(levels):
    for day, arr in levels.items():
        for (item, x), reported in zip(summaries(arr).items(), PAPER[day], strict=True):
            yield {
                "day": day,
                "item": item,
                "n": np.isfinite(x).sum(),
                "mean": np.nanmean(x),
                "sd": np.nanstd(x, ddof=1),
                "supplement_mean": reported,
                "difference": np.nanmean(x) - reported,
            }


def reconcile(levels, measures, figure):
    """Compare published and reconstructed Fig. 3 as sets of paired values, without a row key."""
    diff = np.diff(measures[NAMES[0]], axis=1).ravel()
    for k, x in summaries(levels[1]).items():
        for label, scale in [
            ("difference", 1.0),
            ("half_difference", 0.5),
            ("daily", 1 / 27),
        ]:
            y = diff * scale
            # This joint comparison is descriptive. Check each marginal separately as well.
            cost = np.abs(x[:, None] - figure[None, :, 0]) + np.abs(
                y[:, None] - figure[None, :, 1]
            )
            i, j = linear_sum_assignment(cost)
            dx = np.abs(x[i] - figure[j, 0])
            dy = np.abs(y[i] - figure[j, 1])
            yield {
                "exposure": k,
                "csf": label,
                "n": len(i),
                "blood_abs_mean": dx.mean(),
                "sorted_blood_max": np.max(np.abs(np.sort(x) - np.sort(figure[:, 0]))),
                "sorted_csf_max": np.max(np.abs(np.sort(y) - np.sort(figure[:, 1]))),
                "sorted_blood_mean": np.mean(
                    np.abs(np.sort(x) - np.sort(figure[:, 0]))
                ),
                "sorted_csf_mean": np.mean(np.abs(np.sort(y) - np.sort(figure[:, 1]))),
                "blood_abs_max": dx.max(),
                "csf_abs_mean": dy.mean(),
                "csf_abs_max": dy.max(),
                "blood_rank_same": np.array_equal(
                    rankdata(x[i]), rankdata(figure[j, 0])
                ),
                "csf_rank_same": np.array_equal(rankdata(y[i]), rankdata(figure[j, 1])),
                "within_0.01_both": int(
                    ((dx <= 0.01 + 1e-10) & (dy <= 0.01 + 1e-10)).sum()
                ),
            }


@lru_cache(maxsize=8)
def allocations(n):
    return np.array(list(permutations(range(n))), dtype=np.int16)


def centered_ranks(x):
    v = rankdata(x)
    return v - v.mean()


def correlation(x, y):
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return x @ y / d if d > 1e-12 else np.nan


def exact(x, y):
    a, b = centered_ranks(x), centered_ranks(y)
    c = correlation(a, b)
    assert np.isfinite(c)
    perm = allocations(len(a))
    count = (np.abs(a[perm] @ b) >= abs(a @ b) - 1e-10).sum()
    return c, len(perm), count, count / len(perm)


def remove(x, z):
    return x - (x @ z) * z / (z @ z) if z @ z > 1e-12 else x


def evidence(x, m):
    good = np.isfinite(x) & np.isfinite(m).all(axis=1)
    x = x[good]
    pre, end = m[good].T
    y = end - pre
    a, b, z = map(centered_ranks, (x, y, pre))
    rho, n, tail, p = exact(x, y)
    estimates = np.array(
        [
            correlation(
                centered_ranks(np.delete(x, i)), centered_ranks(np.delete(y, i))
            )
            for i in range(len(x))
        ]
    )
    return {
        "n": len(x),
        "rho": rho,
        "min_omit": np.nanmin(estimates),
        "max_omit": np.nanmax(estimates),
        "n_omit_finite": np.isfinite(estimates).sum(),
        "rho_baseline": correlation(a, z),
        "rho_partial": correlation(remove(a, z), remove(b, z)),
        "permutations": n,
        "as_extreme": tail,
        "p": p,
    }


def forecast(features, y, train, held):
    a = features[train]
    sd = a.std(axis=0)
    z = (features - a.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)
    z[:, sd <= 1e-12] = 0.0
    baseline = y[train].mean()
    pred = [baseline]
    for p in [1, 2]:
        x = z[train, :p]
        b = np.linalg.solve(x.T @ x + len(x) * np.eye(p), x.T @ (y[train] - baseline))
        pred.append(baseline + z[held, :p] @ b)
    return np.array(pred)


def errors(exposure, m):
    ok = np.isfinite(exposure) & np.isfinite(m).all(axis=1)
    before, after = m[ok].T
    y = after - before
    features = np.c_[before, np.log1p(exposure[ok])]
    rng = np.random.default_rng(12513)
    for frac, draws in [(0.5, 50), (0.75, 50), (1.0, 1)]:
        e = []
        n = round(frac * (len(y) - 1))
        for i in range(len(y)):
            others = np.delete(np.arange(len(y)), i)
            per_person = []
            for _ in range(draws):
                idx = (
                    others if n == len(others) else rng.choice(others, n, replace=False)
                )
                assert i not in idx
                per_person.append(forecast(features, y, idx, i) - y[i])
            e.append(per_person)
        err = np.asarray(e)
        for col, model in enumerate(["mean", "baseline", "baseline_peak"]):
            vals = err[:, :, col]
            yield {
                "model": model,
                "fraction": frac,
                "n": len(y),
                "train": n,
                "draws": draws,
                "mse": np.mean(vals**2, axis=1).mean(),
                "mae": np.mean(abs(vals), axis=1).mean(),
            }


def assessment(levels, measures, clear):
    rows = []
    pred = []
    for mode, keep in [("figure1", np.ones(len(clear), bool)), ("unambiguous", clear)]:
        part = []
        for day, level in levels.items():
            x = level[keep].max(axis=1)
            for label, m in measures.items():
                key = {"source": mode, "day": day, "measure": label}
                part.append({**key, **evidence(x, m[keep])})
                pred.extend([{**key, **v} for v in errors(x, m[keep])])
        frame = pd.DataFrame(part)
        frame["holm"] = holm(frame.p.values)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(pred)


def analyze(folder, write):
    levels, m, slopes, checks, clear = crosswalk(folder)
    mapping = pd.DataFrame(reconcile(levels, m, slopes))
    rho, n, k, p = exact(*slopes.T)
    fig = pd.DataFrame(
        [
            {
                "source": "Figure3",
                "n": len(slopes),
                "rho": rho,
                "permutations": n,
                "as_extreme": k,
                "p": p,
            }
        ]
    )
    tests, curves = assessment(levels, m, clear)
    for key, frame in [
        ("blood_check", checks),
        ("blood_summary", pd.DataFrame(describe(levels))),
        ("reconstruction", mapping),
        ("figure3", fig),
        ("association", tests),
        ("exposure_models", curves),
    ]:
        save(key, frame, write)
    print(checks.to_string(index=False))
    print(fig.round(4).to_string(index=False))
    print(
        mapping.loc[(mapping.exposure == "peak") & (mapping.csf == "half_difference")]
        .round(5)
        .to_string(index=False)
    )
    print(
        tests[
            [
                "source",
                "day",
                "measure",
                "n",
                "rho",
                "min_omit",
                "max_omit",
                "rho_partial",
                "p",
                "holm",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        curves[(curves.fraction == 1) & (curves.source == "figure1")]
        .pivot(index=["day", "measure"], columns="model", values="mse")
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    analyze(args.folder, args.write)

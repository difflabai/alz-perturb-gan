"""Stress-test the secondary microglial lipid association in the same Seattle donors."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from anticipate import LIPID
from holdout import forecasts
from sea_data import REGIONS, SUBSETS, get_data, study
from signal_test import pair_corr
from trajectories import PRIMARY, adjustment, paired, people, signatures
from vascular_model import save

REFERENCES = ["HPRT1", "TBP"]
COLUMNS = [
    "Donor ID",
    "Sex",
    "Cognitive Status",
    "Severely Affected Donor",
    "APOE Genotype",
    "Years of education",
    "Overall AD neuropathological Change",
]
DRAWS = 5000


def panels(x, models):
    s = signatures(x, models)
    candidates = {k: s[k] for k in ("lipid", PRIMARY)}
    for k in (1, 2):
        for pair in combinations(LIPID, k):
            candidates["+".join(pair)] = x[list(pair)].mean(1)
    for k in REFERENCES:
        candidates[k] = x[k]
    return pd.DataFrame(candidates, index=x.index), s


def setup(data, extras, visits, models):
    m, x = data
    ids = m.index.intersection(visits.index)
    z = m.loc[ids]
    x = x.loc[ids]
    other = extras.loc[ids]
    if not z.ADNC.equals(other["Overall AD neuropathological Change"]):
        raise ValueError("Check neuropathology labels")
    y = visits.loc[ids, ["memory", "memory_visit", "executive"]]
    candidates, s = panels(x, models)
    geno = other["APOE Genotype"].str.contains("4", na=False).astype(float)
    if other["APOE Genotype"].isna().any():
        raise ValueError("Unknown genotype")
    base = adjustment(z)
    ad = np.column_stack([base, pd.get_dummies(z.ADNC, drop_first=True, dtype=float)])
    risk = np.column_stack([ad, geno, other["Years of education"].to_numpy(float)])
    full = np.column_stack([risk, z.case])
    keep = ~other["Severely Affected Donor"].eq("Y").to_numpy()
    return (
        candidates,
        s,
        y,
        {
            "base": base,
            "pathology": ad,
            "risk": risk,
            "dementia": full,
            "exclude severe": base,
        },
        keep,
    )


def diagnose(scores, y, z, draws=DRAWS):
    a = scores.to_numpy(float)
    b = y.to_numpy(float)
    boot = np.random.default_rng(7754).integers(0, len(b), (draws, len(b)))
    if not np.isfinite(np.column_stack([a, b, z])).all():
        raise ValueError("Incomplete analysis")
    point, samples = paired(a, b, z, boot)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    rank = pair_corr(rankdata(a, axis=0), rankdata(b, axis=0), z)
    deleted = []
    for i in range(len(b)):
        ok = np.arange(len(b)) != i
        deleted.append(pair_corr(a[ok], b[ok], z[ok]))
    low = np.min(deleted, axis=0)
    high = np.max(deleted, axis=0)
    return [
        {
            "people": len(a),
            "marker": k,
            "outcome": d,
            "r": point[i, j],
            "low": lo[i, j],
            "high": hi[i, j],
            "rank": rank[i, j],
            "deletion_min": low[i, j],
            "deletion_max": high[i, j],
        }
        for i, k in enumerate(scores)
        for j, d in enumerate(y)
    ]


def estimates(z, y):
    if not np.isfinite(z).all() or not np.isfinite(y).all():
        raise ValueError("Missing values")
    out = []
    for i in range(len(y)):
        inside = np.arange(len(y)) != i
        out.append(z[i] @ np.linalg.lstsq(z[inside], y[inside], rcond=None)[0])
    return np.asarray(out)


def compare(base, scores, y):
    a = scores[["lipid", PRIMARY]].to_numpy()
    features = {
        "mean": np.ones((len(y), 1)),
        "base": base,
        "lipid": np.column_stack([base, a[:, 0]]),
        PRIMARY: np.column_stack([base, a[:, 1]]),
        "both": np.column_stack([base, a]),
    }
    errors = {k: np.square(estimates(z, y) - y) for k, z in features.items()}
    return [
        {
            "method": k,
            "people": len(y),
            "mse": v.mean(),
            "gain_from_base": 1 - v.mean() / errors["base"].mean(),
            "gain_from_mean": 1 - v.mean() / errors["mean"].mean(),
            "mae": np.sqrt(v).mean(),
            "wins_vs_base": (v < errors["base"]).sum(),
        }
        for k, v in errors.items()
    ]


def maximum_test(values, draws=DRAWS):
    people = (
        values[REGIONS[0]][0]
        .index.intersection(values[REGIONS[1]][0].index)
        .sort_values()
    )
    if len(people) == 0 or not people.is_unique:
        raise ValueError("Need one row per common donor")
    rng = np.random.default_rng(7754)
    ix = np.array([rng.permutation(len(people)) for _ in range(draws)])
    results = {}
    null = {}
    for region, (scores, y, z) in values.items():
        if not (
            scores.index.is_unique
            and scores.index.equals(y.index)
            and len(z) == len(scores)
        ):
            raise ValueError("Misaligned sample")
        pos = scores.index.get_indexer(people)
        a = scores.loc[people].to_numpy()
        b = y.loc[people].to_numpy()
        cov = z[pos]
        fit = cov @ np.linalg.lstsq(cov, b, rcond=None)[0]
        resid = b - fit
        results[region] = pair_corr(a, b, cov)
        null[region] = np.stack([pair_corr(a, fit + resid[sel], cov) for sel in ix])
    if not all(
        np.isfinite(t).all() for t in list(null.values()) + list(results.values())
    ):
        raise ValueError("Undefined test")
    largest = np.max([np.max(np.abs(v), axis=(1, 2)) for v in null.values()], axis=0)
    out = []
    for region, (scores, y, _) in values.items():
        values0 = results[region]
        for i, label in enumerate(scores):
            for j, domain in enumerate(y):
                stat = values0[i, j]
                out.append(
                    {
                        "region": region,
                        "marker": label,
                        "outcome": domain,
                        "people": len(people),
                        "r": stat,
                        "p": (1 + sum(np.abs(null[region][:, i, j]) >= abs(stat)))
                        / (draws + 1),
                        "p_max": (1 + sum(largest >= abs(stat))) / (draws + 1),
                    }
                )
    return pd.DataFrame(out)


def run(folder, write):
    get_data(folder)
    data = study(folder)
    extra = pd.read_excel(folder / "cohort.xlsx", usecols=COLUMNS).set_index(
        "Donor ID", verify_integrity=True
    )
    v = people(pd.read_excel(folder / "cognition.xlsx"))
    models = forecasts()
    rows = []
    errors = []
    sets = {}
    for region in REGIONS:
        x, s, y, variants, keep = setup(data[region][SUBSETS[0]], extra, v, models)
        sets[region] = (s, y[["memory", "executive"]], variants["base"])
        for key, z in variants.items():
            eligible = keep if key == "exclude severe" else np.ones(len(s), dtype=bool)
            ok = eligible & np.isfinite(z).all(1)
            sub = x.loc[ok] if key == "base" else x.loc[ok, ["lipid", PRIMARY]]
            out = diagnose(sub, y.loc[ok], z[ok])
            rows.extend(dict(region=region, controls=key, **r) for r in out)
            if key in ("base", "pathology"):
                res = compare(z[ok], sub, y.loc[ok, "memory"].to_numpy())
                errors.extend(dict(region=region, controls=key, **r) for r in res)
    corr = pd.DataFrame(rows)
    mse = pd.DataFrame(errors)
    mx = maximum_test(sets)
    if len(mx) != 48 or not (mx.people == 65).all():
        raise ValueError("Unexpected permutation family")
    save("sensitivity.csv", corr, write)
    save("memory_error.csv", mse, write)
    save("selection.csv", mx, write)
    print(corr[(corr.outcome == "memory")].round(4).to_string(index=False))
    print(mse.round(4).to_string(index=False))
    print(mx.sort_values("p_max").head(6).round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.folder, a.write)

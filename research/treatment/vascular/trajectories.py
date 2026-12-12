"""Relate fixed PsychAD signatures to independent, earlier cognitive trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from anticipate import PANEL, TARGET
from holdout import differences, forecasts, state
from sea_data import REGIONS, SUBSETS, get_data, study
from signal_test import pair_corr, programming
from vascular_model import HERE, save

DOMAINS = {"memory": ("slope_zmem0", "MEM_E"), "executive": ("slope_zexf0", "EXF_E")}
PRIMARY = "separate 3000"
SIMPLE = [
    TARGET,
    "lipid",
    "negative homeostatic",
    "lipid minus homeostatic",
    "direct",
    "empirical",
]


def visit_slope(d, col):
    z = d[["age_vis", col]].dropna()
    if z.age_vis.nunique() < 3:
        return np.nan
    a = z.age_vis.to_numpy(float, copy=True)
    a -= a.mean()
    return float(a @ (z[col].to_numpy(float) - z[col].mean()) / (a @ a))


def people(visits):
    frame = visits.loc[visits.study.eq("ACT")]
    if (
        frame["Donor ID"].isna().any()
        or frame.empty
        or frame.duplicated(["Donor ID", "visit"]).any()
    ):
        raise ValueError("Missing or repeated visit identifier")
    rows = {}
    for person, d in frame.groupby("Donor ID"):
        rows[person] = {"visits": len(d)}
        for domain, (slope, measure) in DOMAINS.items():
            published = d[slope].dropna().unique()
            if len(published) > 1:
                raise ValueError("Conflicting released estimates")
            rows[person][domain] = published[0] if len(published) else np.nan
            rows[person][domain + "_visit"] = visit_slope(d, measure)
    return pd.DataFrame.from_dict(rows, orient="index")


def adjustment(d, diagnosis=False):
    # Age and PMI are ordinal bins. Treat both categorically.
    indicators = pd.get_dummies(
        d[["Age at death", "PMI"]], drop_first=True, dtype=float
    )
    if set(d.sex) != {"female", "male"}:
        raise ValueError("Unexpected sex encoding")
    controls = [np.ones(len(d))]
    if diagnosis:
        controls.append(d.case.to_numpy(float))
    controls.extend(
        [
            d.sex.eq("female").to_numpy(float),
            indicators.to_numpy(),
            np.log(d[["n", "depth"]].to_numpy()),
        ]
    )
    z = np.column_stack(controls)
    if not np.isfinite(z).all() or np.linalg.matrix_rank(z) != z.shape[1]:
        raise ValueError("Invalid control matrix")
    return z


def signatures(x, models):
    v = state(x)
    results = {
        TARGET: x[TARGET],
        "lipid": v[:, 0],
        "negative homeostatic": -v[:, 1],
        "lipid minus homeostatic": v[:, 0] - v[:, 1],
    }
    for _, item in models.iterrows():
        if item.method == "zero":
            continue
        direction = item[PANEL].to_numpy(dtype=float)
        length = np.linalg.norm(direction)
        if not length > 0:
            raise ValueError("Degenerate contrast")
        name = item.method + (f" {int(item.step)}" if item.step else "")
        results[name] = x[PANEL].to_numpy(dtype=float) @ (direction / length)
    return pd.DataFrame(results, index=x.index)


def resampling(size, draws=5000):
    return np.random.default_rng(4711).integers(0, size, (draws, size))


def paired(a, b, z, boot):
    actual = pair_corr(a, b, z)
    samples = np.stack([pair_corr(a[ix], b[ix], z[ix]) for ix in boot])
    if not np.isfinite(actual).all() or not np.isfinite(samples).all():
        raise ValueError("Undefined adjusted correlations")
    return actual, samples


def slopes(meta, x, measured, models, region, draws=5000):
    ids = meta.index.intersection(measured.index)
    d = meta.loc[ids]
    qc = measured.loc[ids]
    if qc[list(DOMAINS)].isna().any().any():
        raise ValueError("Revisit domain denominators")
    v = x.loc[ids]
    scores = signatures(v, models)
    y = qc[list(DOMAINS)].to_numpy(dtype=float)
    cov = adjustment(d)
    boot = resampling(len(ids), draws)
    a = scores.to_numpy(float)
    raw = pair_corr(a, y)
    point, samples = paired(a, y, cov, boot)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    base = scores.columns.get_loc(PRIMARY)
    gap = point - point[base]
    gaps = samples - samples[:, [base], :]
    left, right = np.quantile(gaps, [0.025, 0.975], axis=0)
    rows = []
    checks = []
    for j, domain in enumerate(DOMAINS):
        available = qc[[domain, domain + "_visit"]].dropna()
        checks.append(
            {
                "region": region,
                "domain": domain,
                "people": len(d),
                "visits": int(qc.visits.sum()),
                "simple_slopes": len(available),
                "agreement": available.corr().iloc[0, 1],
            }
        )
        for i, label in enumerate(scores.columns):
            rows.append(
                {
                    "region": region,
                    "domain": domain,
                    "marker": label,
                    "adjustment": "base",
                    "people": len(ids),
                    "raw": raw[i, j],
                    "r": point[i, j],
                    "low": lo[i, j],
                    "high": hi[i, j],
                    "advantage": gap[i, j],
                    "advantage_low": left[i, j],
                    "advantage_high": right[i, j],
                }
            )
    adnc = pd.get_dummies(d.ADNC, drop_first=True, dtype=float).to_numpy()
    if adnc.shape[1] != 3:
        raise ValueError("Missing ADNC stratum")
    main = np.column_stack([cov, state(v)])
    for name, z in (("state", main), ("state and ADNC", np.column_stack([main, adnc]))):
        t, s = paired(a[:, [0]], y, z, boot)
        l, h = np.quantile(s, [0.025, 0.975], axis=0)
        for j, domain in enumerate(DOMAINS):
            rows.append(
                {
                    "region": region,
                    "domain": domain,
                    "marker": TARGET,
                    "adjustment": name,
                    "people": len(ids),
                    "r": t[0, j],
                    "low": l[0, j],
                    "high": h[0, j],
                }
            )
    return rows, checks, ids


def endothelial(data, region, draws=5000):
    (m, a), (d, b) = (data[k] for k in SUBSETS)
    ids = m.index.intersection(d.index)
    x = a.loc[ids, [TARGET]].to_numpy()
    y = programming(b.loc[ids]).to_numpy()
    z = np.column_stack(
        [adjustment(m.loc[ids], True), np.log(d.loc[ids, ["n", "depth"]].to_numpy())]
    )
    v, e = paired(x, y, z, resampling(len(ids), draws))
    raw = pair_corr(x, y)
    l, h = np.quantile(e, [0.025, 0.975], axis=0)
    return [
        {
            "region": region,
            "people": len(ids),
            "index": k,
            "raw": raw[0, i],
            "r": v[0, i],
            "low": l[0, i],
            "high": h[0, i],
        }
        for i, k in enumerate(programming(b).columns)
    ]


def triage(df, qc, psychad):
    f = df.set_index(
        ["marker", "region", "domain", "adjustment"], verify_integrity=True
    )

    def pull(marker=TARGET, region="DLPFC", domain="memory", model="base"):
        return f.loc[(marker, region, domain, model)]

    target = pull()
    if len(qc) != 4 or qc.duplicated(["region", "domain"]).any():
        raise ValueError("Incomplete directional checks")
    aligned = bool((qc.agreement > 0).all())
    support = bool(
        target.r <= -0.25
        and target.high < 0
        and pull(model="state").r < 0
        and pull(region="MTG").r < 0
        and pull(domain="executive").r < 0
    )
    gains = all(pull(k).advantage >= 0.05 and pull(k).advantage_low > 0 for k in SIMPLE)
    repeat = bool(
        pull(PRIMARY, region="MTG").r < 0 and pull(PRIMARY, domain="executive").r < 0
    )
    return {
        "directions_checked": aligned,
        "memory_and_consistency": support,
        "psychad": bool(psychad),
        "tissue_priority": bool(psychad and aligned and support),
        "primary_model_advantages": gains,
        "primary_model_signs": repeat,
        "model_priority": bool(aligned and gains and repeat),
    }


def run(folder, write):
    models = forecasts()
    get_data(folder)
    data = study(folder, write)
    observed = people(pd.read_excel(folder / "cognition.xlsx"))
    if len(observed) != 69:
        raise ValueError("Different ACT sample")
    results, checks, vascular, clinical = [], [], [], []
    persons = []
    for region in REGIONS:
        d, x = data[region][SUBSETS[0]]
        if not x.index.equals(d.index):
            raise ValueError("Misaligned profile")
        r, q, ids = slopes(d, x, observed, models, region)
        persons.append(ids)
        results.extend(r)
        checks.extend(q)
        vascular.extend(endothelial(data[region], region))
        z = adjustment(d, True)
        tab = differences(x, z, seed=4711, extras=True)
        clinical.append(tab.assign(region=region))
    output = pd.DataFrame(results)
    quality = pd.DataFrame(checks)
    contrasts = pd.concat(clinical, ignore_index=True)
    assessment = triage(
        output,
        quality,
        json.loads((HERE / "replicate.json").read_text())["replicated_in_stratum"],
    )
    assessment["act_overlap"] = len(persons[0].intersection(persons[1]))
    save("sea_slopes.csv", output, write)
    save("sea_quality.csv", quality, write)
    save("sea_cognition.csv", contrasts, write)
    save("sea_vascular.csv", pd.DataFrame(vascular), write)
    save("sea_assessment.json", assessment, write)
    print(quality.round(4).to_string(index=False))
    print(
        output.loc[
            output.marker.isin(
                [TARGET, PRIMARY, "direct", "lipid", "lipid minus homeostatic"]
            )
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        contrasts[contrasts.gene.isin([TARGET, "lipid", "homeostatic"])]
        .round(4)
        .to_string(index=False)
    )
    print(assessment)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.folder, a.write)

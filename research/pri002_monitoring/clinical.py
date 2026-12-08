"""Match measured repeated-dose exposure to CSF and memory outcomes in the trial."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, t

# isort: split
from cohort import book, profiles, table


def observations(cache):
    main, extra = book(cache, 4), book(cache, 5)
    csf, mem = main["Table 3"], extra["Table S5"]
    rows = []
    for arm, n in [("active", 9), ("placebo", 10)]:
        offset = 0 if arm == "active" else 13
        for i in range(1, n + 1):
            r = i + (3 if arm == "active" else 17)
            assert i == csf.cell(i + 3, 1 + offset).value == mem.cell(r, 1).value
            rows.append(
                {
                    "arm": arm,
                    "person": i,
                    "oligomers_1": csf.cell(i + 3, 10 + offset).value,
                    "oligomers_28": csf.cell(i + 3, 11 + offset).value,
                    "cerad_1": mem.cell(r, 20).value,
                    "cerad_56": mem.cell(r, 22).value,
                    "wms_1": mem.cell(r, 23).value,
                    "wms_56": mem.cell(r, 25).value,
                }
            )
    source = main["Figure3_correlation"]
    figure = pd.DataFrame(
        [(source.cell(r, 1).value, source.cell(r, 2).value) for r in range(2, 11)],
        columns=["published_plasma", "published_slope"],
    )
    main.close()
    extra.close()
    d = pd.DataFrame(rows)
    for col in d.columns[2:]:
        d[col] = pd.to_numeric(d[col], errors="raise")
    for measure, end in [("oligomers", 28), ("cerad", 56), ("wms", 56)]:
        d[measure] = d[f"{measure}_{end}"] - d[f"{measure}_1"]
    return d, figure


def correlation(data, x, y):
    paired = data[[x, y]].dropna()
    rho = spearmanr(paired[x], paired[y]).statistic
    # Exact conditional on the observed ranks, enumerating all outcomes within the small panel.
    xs = rankdata(paired[x])
    xs -= xs.mean()
    ys = rankdata(paired[y])
    ys -= ys.mean()
    reference = abs(xs @ ys)
    permuted = np.asarray(list(permutations(ys)))
    p = (np.abs(permuted @ xs) >= reference - 1e-11).mean()
    return {
        "predictor": x,
        "outcome": y,
        "n": len(paired),
        "spearman_rho": rho,
        "permutation_p_two_sided": p,
    }


def mean_difference(a, b):
    a, b = a.dropna(), b.dropna()
    delta = a.mean() - b.mean()
    v1, v2 = a.var() / len(a), b.var() / len(b)
    se = (v1 + v2) ** 0.5
    df = (v1 + v2) ** 2 / (v1**2 / (len(a) - 1) + v2**2 / (len(b) - 1))
    margin = t.ppf(0.975, df) * se
    return {
        "n_active": len(a),
        "n_placebo": len(b),
        "active_mean_change": a.mean(),
        "placebo_mean_change": b.mean(),
        "difference": delta,
        "lower95": delta - margin,
        "upper95": delta + margin,
    }


def clinical(cache, write):
    d, fig = observations(cache)
    exposure = (
        profiles(cache, 28)
        .reset_index()[["person", "c1", "late", "total"]]
        .assign(arm="active")
    )
    d = d.merge(exposure, on=["arm", "person"], how="left", validate="one_to_one")
    table("clinical_observations.csv", d, write)
    active = d[d.arm == "active"].copy()
    tests = [
        correlation(active, "late", outcome)
        for outcome in ("oligomers", "cerad", "wms")
    ]
    tests.append(correlation(fig, "published_plasma", "published_slope"))
    d_one = profiles(cache, 1)
    sources = {
        col: d_one[col].to_numpy() for col in ("c05", "c1", "c2", "c4", "late", "total")
    }
    sources["observed_cmax"] = d_one[["c05", "c1", "c2", "c4"]].max(axis=1).to_numpy()
    active["day1_peak"] = active.person.map(
        d_one[["c05", "c1", "c2", "c4"]].max(axis=1)
    )
    active["oligomer_log2_ratio"] = np.log2(active.oligomers_28 / active.oligomers_1)
    # Peak values are distinct and recover the Figure 3 pairs to the source rounding.
    match = active.sort_values("day1_peak").copy()
    f = fig.sort_values("published_plasma")
    assert np.allclose(match.day1_peak, f.published_plasma, rtol=0, atol=0.005)
    assert np.allclose(
        match.oligomer_log2_ratio, f.published_slope, rtol=0, atol=0.0006
    )
    match["figure3_x"] = f.published_plasma.to_numpy()
    match["figure3_y"] = f.published_slope.to_numpy()
    table(
        "figure3_pairs.csv",
        match[["person", "day1_peak", "figure3_x", "oligomer_log2_ratio", "figure3_y"]],
        write,
    )
    for predictor, outcome in [
        ("day1_peak", "oligomers"),
        ("day1_peak", "oligomer_log2_ratio"),
        ("late", "oligomer_log2_ratio"),
    ]:
        tests.append(correlation(active, predictor, outcome))
    table("clinical_correlations.csv", pd.DataFrame(tests), write)
    audit = [
        {
            "candidate": k,
            "max_abs_sorted_difference": np.max(
                np.abs(np.sort(v) - np.sort(fig.published_plasma))
            ),
        }
        for k, v in sources.items()
    ]
    table("figure3_exposure_check.csv", pd.DataFrame(audit), write)
    table(
        "memory_contrast.csv",
        pd.DataFrame([mean_difference(active.wms, d.loc[d.arm.eq("placebo"), "wms"])]),
        write,
    )
    counts = []
    for arm, g in d.groupby("arm"):
        delta = g.oligomers.dropna()
        counts.append(
            {
                "arm": arm,
                "n": len(delta),
                "declined": (delta < 0).sum(),
                "unchanged": (delta == 0).sum(),
                "mean_change_fM": delta.mean(),
                "median_change_fM": delta.median(),
            }
        )
    table("oligomer_changes.csv", pd.DataFrame(counts), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    clinical(a.cache, a.write)

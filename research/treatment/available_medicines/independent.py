"""Optional independent checks using pandas and statsmodels on the frozen inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import confint_proportions_2indep

from appraise import arms
from registry import HERE, check, read_csv


def intervals(folder):
    errors = []
    rows = [r for r in read_csv(folder / "records.csv") if r["measure"] == "people"]
    rows.extend(read_csv(folder / "supplement.csv"))
    for r in rows:
        x, n, y, m = arms(r)
        lo, hi = confint_proportions_2indep(
            x, n, y, m, compare="diff", method="newcomb", alpha=0.05
        )
        got = [float(r[k]) for k in ("difference_pp", "low_pp", "high_pp")]
        errors.append(
            np.max(np.abs(np.array(got) - 100 * np.array([x / n - y / m, lo, hi])))
        )
    check(
        np.isfinite(errors).all() and max(errors) < 1e-10,
        "Independent interval check failed",
    )
    print(
        len(errors),
        "intervals verified. Maximum absolute deviation",
        max(errors),
        "percentage points",
    )


def prices(source, folder, *, extension=False):
    location = HERE / "extension" if extension else HERE
    forms = pd.read_csv(location / "forms.csv", dtype=str)
    us = pd.read_csv(folder / "us.csv", dtype={"ndc11": str})
    eng = pd.read_csv(folder / "england.csv", dtype={"bnf_code": str})
    rates = pd.read_csv(source / "nadac.csv", encoding="latin1", dtype={"NDC": str})
    day = rates[rates["As of Date"] == "12/23/2026"]
    merged = forms.dropna(subset=["us_description"]).merge(
        day,
        left_on=["us_description", "category"],
        right_on=["NDC Description", "Classification for Rate Setting"],
        validate="one_to_many",
    )
    counts = merged.groupby("id")["NDC"].nunique()
    compare = us.merge(
        merged, left_on=["id", "ndc11"], right_on=["id", "NDC"], validate="one_to_one"
    )
    check(
        set(us.id)
        == set(forms.dropna(subset=["us_description"]).id)
        == set(compare.id),
        "US presentation missing",
    )
    check(
        (compare.usd == compare["NADAC Per Unit"]).all()
        and (compare.unit == compare["Pricing Unit"]).all(),
        "US prices",
    )
    check(
        (counts.sort_index() == us.set_index("id").priced_ndcs.sort_index()).all(),
        "US package counts",
    )
    key = "GENERIC_BNF_EQUIVALENT_CODE"
    df = pd.read_csv(
        source / "pca.csv",
        encoding="latin1",
        usecols=[key, "ITEMS", "TOTAL_QUANTITY", "NIC", "YEAR_MONTH"],
    )
    check(set(df.YEAR_MONTH) == {202610}, "Incorrect month")
    sub = df[df[key].isin(forms.england_code.dropna())]
    totals = sub.groupby(key)[["ITEMS", "TOTAL_QUANTITY", "NIC"]].sum()
    compare = eng.merge(
        totals, left_on="bnf_code", right_index=True, validate="one_to_one"
    )
    check(
        set(eng.id) == set(forms.dropna(subset=["england_code"]).id) == set(compare.id),
        "English product missing",
    )
    check((compare["items"] == compare.ITEMS).all(), "Item totals")
    for a, b in [("quantity", "TOTAL_QUANTITY"), ("nic_gbp", "NIC")]:
        np.testing.assert_allclose(compare[a], compare[b], atol=1e-6, rtol=0)
    np.testing.assert_allclose(
        compare.gbp_per_unit,
        compare.NIC / compare.TOTAL_QUANTITY,
        atol=0.00000051,
        rtol=0,
    )
    print(
        len(us),
        "US pharmacy prices and",
        len(eng),
        "English dispensing aggregates verified",
    )


def continuous(folder):
    """Independent library checks of contrasts, scales and threshold scenarios."""
    from scipy import stats
    from statsmodels.stats.oneway import anova_generic

    for r in read_csv(folder / "resveratrol.csv"):
        mean, sd, n = [float(r["active_" + key]) for key in ("mean", "sd")] + [
            int(r["n_active"])
        ]
        other, t, m = [float(r["placebo_" + key]) for key in ("mean", "sd")] + [
            int(r["n_placebo"])
        ]
        welch = stats.ttest_ind_from_stats(mean, sd, n, other, t, m, equal_var=False)
        delta = mean - other
        se = delta / welch.statistic
        lo, hi = stats.norm.interval(0.95, loc=delta, scale=se)
        np.testing.assert_allclose(
            [delta, se, lo, hi],
            [float(r[k]) for k in ("gap", "se", "lower", "upper")],
            rtol=0,
            atol=1e-10,
        )
    bmd = {
        r["endpoint"]: r
        for r in read_csv(folder / "records.csv")
        if r["comparison"] == "ecko"
    }
    for r in read_csv(folder / "density.csv"):
        entry = bmd[r["endpoint"]]
        z = stats.ttest_ind_from_stats(
            float(entry["treated"]),
            float(entry["treated_spread"]),
            int(entry["n_treated"]),
            float(entry["control"]),
            float(entry["control_spread"]),
            int(entry["n_control"]),
            equal_var=False,
        )
        np.testing.assert_allclose(
            stats.norm.sf(abs(z.statistic)) * 2,
            float(r["approx_p"]),
            rtol=0,
            atol=1e-12,
        )
        check(z.pvalue > 0.5, "Welch test")
    cells = {
        r["endpoint"]: [np.fromstring(c, sep="|") for c in r["values"].split(" / ")]
        for r in read_csv(folder / "numeric.csv")
        if r["study"] == "biotic"
    }
    sizes = np.ravel(cells["participants"])
    for r in read_csv(folder / "four_groups.csv"):
        means, sd = np.array(cells[r["endpoint"]][:-1]).T
        f = anova_generic(means, sd**2, sizes, use_var="equal")
        np.testing.assert_allclose(
            f.statistic, float(r["recalculated_f"]), rtol=0, atol=1e-11
        )
        check(
            f.df == (int(r["df_between"]), int(r["df_within"])),
            "Analysis degrees of freedom",
        )
    print(
        "Two function contrasts, two bone density tests and two four-group tests verified"
    )
    rows = read_csv(folder / "diagnoses.csv")
    for r in rows:
        y, m = int(r["placebo"]), int(r["n_placebo"])
        for agent in ("qgst", "ginkgo"):
            x, n = int(r[agent]), int(r["n_" + agent])
            p = stats.fisher_exact(
                [[x, n - x], [y, m - y]], alternative="two-sided"
            ).pvalue
            np.testing.assert_allclose(
                p, float(r[agent + "_fisher"]), rtol=0, atol=1e-11
            )
            lo, hi = confint_proportions_2indep(
                x, n, y, m, compare="diff", method="newcomb", alpha=0.05
            )
            np.testing.assert_allclose(
                100 * np.array([x / n - y / m, lo, hi]),
                [float(r[agent + k]) for k in ("_pp", "_low", "_high")],
                rtol=0,
                atol=1e-10,
            )
    print(len(rows), "joint diagnostic thresholds verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path)
    p.add_argument("--extension", action="store_true", help="Check the second search")
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    folder = a.tables or HERE / ("extension" if a.extension else "tables")
    intervals(folder)
    if a.extension:
        continuous(folder)
    if a.source:
        prices(a.source, folder, extension=a.extension)

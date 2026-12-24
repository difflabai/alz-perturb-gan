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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path)
    p.add_argument("--extension", action="store_true", help="Check the second search")
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    folder = a.tables or HERE / ("extension" if a.extension else "tables")
    intervals(folder)
    if a.source:
        prices(a.source, folder, extension=a.extension)

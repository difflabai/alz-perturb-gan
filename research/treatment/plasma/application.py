"""Audit source-dependent estimates and calculate nonredundant panel counts."""

import argparse

import pandas as pd

from forecast import HERE, save


def review():
    x = pd.read_csv(HERE / "hypotheses.csv").set_index("name")
    known = pd.DataFrame(
        [
            ("losartan", 0.013, "FDA label"),
            ("losartan carboxylic acid", 0.002, "FDA label"),
            ("quercetin", 0.009, "human plasma"),
            ("EC5026", 0.025, "patent"),
            ("ACY-1083", 0.23, "human plasma"),
            ("KA2507", 0.56, "human plasma"),
        ],
        columns=["name", "reported_fu", "source"],
    ).set_index("name")
    comp = known.join(x[["key", "max_tc", "ridge", "trees"]], validate="one_to_one")
    assert comp.ridge.notna().all()
    comp["ridge_over_reported"] = comp.ridge / comp.reported_fu
    data = pd.read_csv(HERE / "margins.csv")
    selected = data[data.matched_peak & data.nominal_nM.notna()].drop_duplicates(
        ["key", "nominal_nM"]
    )
    counts = []
    for label, d in selected.groupby("disease"):
        counts.append(
            {
                "disease": label,
                "drugs": d.key.nunique(),
                "exposures": len(d),
                "over_ten_total": int(d.nominal_over_total.gt(10).sum()),
                "over_ten_free": int(d.nominal_over_free.gt(10).sum()),
                "over_ten_even_high": int(d.over_ten_even_high.sum()),
            }
        )
    repeat = data[data.matched_peak & data.nominal_nM.notna()]
    assert (
        repeat.groupby(["key", "nominal_nM"]).over_ten_even_high.nunique().eq(1).all()
    )
    glia = pd.read_csv(HERE.parent / "glia/exposure.csv")
    joined = glia.set_index("name").join(
        data[data.panel.eq("glia")].set_index("name")[["total_uM", "free_uM"]],
        validate="one_to_one",
    )
    assert joined.total_uM.notna().all()
    joined["total_ratio"] = joined.total_uM * 1000 / joined.total_peak_nm
    return {
        "panels": pd.DataFrame(counts),
        "anchors": comp.reset_index(),
        "glia_sources": joined[
            ["measurement", "total_peak_nm", "total_uM", "total_ratio", "source"]
        ].reset_index(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    for name, d in review().items():
        print(
            d.drop(columns=["source"], errors="ignore").round(4).to_string(index=False)
        )
        save(name, d, a.write)

"""Descriptive checks on the history picks. New exposure review for entinostat."""

import argparse

import numpy as np
import pandas as pd

from history import verify_history
from study import BASE, EXTRA, HERE, ROOT, STUDY, read, save

KEY = "CHEMBL27759"
STRUCTURE = "INVTYAOGFAGBOE-UHFFFAOYSA-N"
MASS = 376.4
PEAK = [(14, 114.3, 84.0), (4, 109.0, 66.0)]
BINDING = [("cancer", 0.168, 0.0144), ("healthy", 0.188, 0.0075)]
PAPER = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3251867/#tbl3"
FRACTION = "https://pubmed.ncbi.nlm.nih.gov/16028097/"
WEIGHT = "https://pubchem.ncbi.nlm.nih.gov/compound/4261"


def scenario():
    records = []
    for n, peak, sd in PEAK:
        for source, mean, variation in BINDING:
            record = {
                "key": KEY,
                "inchikey": STRUCTURE,
                "weight": MASS,
                "n": n,
                "total_ng_ml": peak,
                "total_sd_ng_ml": sd,
                "total_uM": peak / MASS,
                "binding_group": source,
                "unbound_fraction": mean,
                "fraction_sd": variation,
                "estimate_uM": peak / MASS * mean,
                "peak_source": PAPER,
                "binding_source": FRACTION,
                "weight_source": WEIGHT,
            }
            records.append(record)
    return pd.DataFrame(records)


def run(check):
    _, lists = verify_history()
    a = read(HERE / "history_drugs.csv").set_index("key")
    if a.loc[KEY, "inchikey"] != STRUCTURE:
        raise ValueError("Different material")
    levels = read(ROOT / "wider_plates/levels.csv.gz")
    w = levels[levels.key.isin(a.index) & levels.held.eq(0)].copy()
    cut = (
        read(ROOT / "individual_wells/cutoffs.csv")
        .set_index("view")
        .loc["direct", "cutoff"]
    )
    hi = w[w.pert_dose.eq(10)].set_index("key").loc[a.index]
    if hi.plates.isna().any() or not hi.later_direct.isna().equals(hi.plates.eq(1)):
        raise ValueError("Missing results")
    z = a[
        [
            "name",
            "target_call",
            "lower_call",
            "unbound",
            "rank_" + BASE,
            "rank_" + EXTRA,
        ]
    ].join(
        hi[
            [
                "plates",
                "first",
                "later_direct",
                "direct",
                "min_direct",
                "growth",
                "panel",
                "A549",
            ]
        ]
    )
    z["cutoff"] = cut
    z["repeat"] = (
        (z["first"].gt(cut) & z.later_direct.gt(cut))
        .astype(float)
        .where(z.plates.ge(2))
    )
    z["strict"] = (
        (z.direct.gt(cut) & z.min_direct.gt(cut)).astype(float).where(z.plates.ge(2))
    )
    result = []
    for method, keys in lists["all"].items():
        x = z.loc[keys]
        result.append(
            {
                "method": method,
                "repeats": x["repeat"].sum(),
                "unknown": x["repeat"].isna().sum(),
                "strict": x.strict.sum(),
                "warnings": x.growth.eq("warning").sum(),
                "growth_unknown": x.growth.eq("unknown").sum(),
                "names": "|".join(x.loc[x["repeat"].eq(1), "name"]),
            }
        )
    ranges = scenario()
    dose = w[w.key.eq(KEY)][
        [
            "key",
            "pert_dose",
            "plates",
            "direct",
            "min_direct",
            "first",
            "later_direct",
            "growth",
            "panel",
            "A549",
        ]
    ].copy()
    plates = read(ROOT / "wider_plates/plates.csv.gz")
    data = plates[plates.key.eq(KEY)].copy()
    data["hit"] = data.direct.gt(cut).astype(int)
    q = data.groupby("pert_dose")
    dose["cutoff"] = cut
    if (
        not np.array_equal(dose.plates, dose.pert_dose.map(q.size()))
        or data.duplicated(["pert_dose", "rna_plate"]).any()
    ):
        raise ValueError("Unequal or duplicated plates")
    dose["above"] = dose.pert_dose.map(q.hit.sum())
    dose["lower_estimate"] = dose.pert_dose.le(ranges.estimate_uM.min())
    dose["upper_estimate"] = dose.pert_dose.le(ranges.estimate_uM.max())
    dose["upper_total"] = dose.pert_dose.le(ranges.total_uM.max())
    dose["mean_hit"] = dose.direct.gt(cut)
    dose["all_repeat"] = (
        ((dose.direct > cut) & (dose.min_direct > cut))
        .astype(float)
        .where(dose.plates.ge(2))
    )
    small = dose[dose.upper_estimate]
    high = dose[dose.pert_dose.eq(10)]
    print(
        STUDY,
        len(z),
        z["repeat"].count(),
        int(z["repeat"].sum()),
        len(small),
        small.plates.sum(),
        small.above.sum(),
        high[["plates", "above"]].values.tolist(),
    )
    for x, f in [
        (z.reset_index(), "history_repeats"),
        (pd.DataFrame(result), "history_follow"),
        (dose, "entinostat"),
        (ranges, "entinostat_peaks"),
    ]:
        save(x, f + ".csv", check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))

"""Check proposed Alzheimer lab levels against reported total spinal-fluid levels."""

import argparse
from itertools import combinations
from math import isclose

from compare_bounds import index
from tables import STUDY, rows, save

LABELS = {
    "nilotinib": "both at two group peaks in Alzheimer study",
    "bosutinib": "lower only after repeat use in a different dementia",
    "imatinib": "maximum below higher level in leukemia",
    "metoprolol": "both in one paper, median below either in another",
    "pindolol": "both in eight samples, four other samples undetected",
    "riluzole": "both in one sample in spinal cord injury",
    "cimetidine": "both in intravenous summary only",
    "dabrafenib": "posted zero for one person, detection limit unclear",
    "quinidine": "ratio in humans, no absolute level used",
    "lidocaine": "intravenous study, ratio alone not converted",
    "zolmitriptan": "brain imaging is a different measurement",
    "albendazole": "metabolite levels cannot be assigned to parent",
    "thalidomide": "nonhuman evidence cannot establish human concentration",
    "lorazepam": "no matching total verified here",
    "midodrine": "no matching total verified here",
    "nilutamide": "no matching total verified here",
}


def run(check):
    if STUDY != "alz":
        raise ValueError("study")
    plans = index(
        [r for r in rows("../active_parent/plans.csv") if r["kept"] == "True"]
    )
    names = {r["name"]: k for k, r in plans.items()}
    if names.keys() != LABELS.keys():
        raise ValueError("plans")
    mass = index(rows("mass.csv"))
    models = {
        r["method"]: set(r["medicines"].split("|"))
        for r in rows("../what_changes/models.csv")
        if r["rule"] == "before" and r["assumption"] == "keep previous misses"
    }
    if len(models) != 33:
        raise ValueError("models")
    registry = rows("spinal.csv")
    if not any(
        r["name"] == "nilotinib" and r["conflict"] == "True" and r["value"] == "1.2"
        for r in registry
    ):
        raise ValueError("nilotinib conflict")
    ng, nm = sorted(
        [r for r in registry if r["name"] == "bosutinib"], key=lambda r: r["outcome"]
    )
    if (
        ng["unit"] != "ng/ml"
        or nm["unit"] != "nM"
        or not isclose(
            float(ng["value"]) * 1000 / float(mass[names["bosutinib"]]["mass"]),
            float(nm["value"]),
            abs_tol=0.005,
        )
    ):
        raise ValueError("bosutinib")
    raw = rows("fluid_sources.csv")
    if float(nm["value"]) != float(
        next(r for r in raw if r["name"] == "bosutinib" and r["order"] == "repeated")[
            "value"
        ]
    ):
        raise ValueError("bosutinib peak")
    for r in rows("../target_check/spinal_fluid.csv"):
        raw.append(
            {
                "name": r["name"],
                "order": "previous study",
                "population": "leukemia",
                "route": "oral",
                "count": r["people"],
                "count_means": r["pairs"] + " paired samples",
                "stat": r["stat"],
                "unit": "nM",
                "value": r["total_nM"],
                "source": r["source"],
            }
        )
    result = []
    for r in raw:
        k = names[r["name"]]
        plan = plans[k]
        low = 1000 * float(plan["new_low"])
        high = 1000 * float(plan["new_high"])
        values = r["value"].split("|")
        if r["stat"] == "individual" and len(values) != int(r["count"]):
            raise ValueError("denominator")
        if not 0 < low < high or r["unit"] not in {"ng/mL", "nM"}:
            raise ValueError("units")
        for i, v in enumerate(values, 1):
            val = (
                None
                if v == "ND"
                else (
                    float(v)
                    if r["unit"] == "nM"
                    else float(v) * 1000 / float(mass[k]["mass"])
                )
            )
            if val is not None and val <= 0:
                raise ValueError("nonpositive observation")
            result.append(
                dict(
                    key=k,
                    **{**r, "value": v},
                    position=i,
                    total_nM=val,
                    lower_nM=low,
                    higher_nM=high,
                    lower_fits=None if val is None else val >= low,
                    higher_fits=None if val is None else val >= high,
                    half_covers_high=None if val is None else val >= 2 * high,
                    route_listed=r["route"].upper() in mass[k]["routes"].split("|"),
                )
            )
    coverage = []
    touched = set()
    freq = {}
    for name, k in sorted(names.items()):
        yes = {s for s, v in models.items() if name in v}
        pg = {"ParticleGAN", "ParticleGAN repeat"}
        diffs = {
            (l, r)
            for l, r in combinations(sorted(models), 2)
            if (l in yes) != (r in yes)
        }
        pdiff = {d for d in diffs if pg.intersection(d)}
        p = plans[k]
        if (len(yes), len(diffs), len(pdiff)) != tuple(
            int(p[f]) for f in ("lists", "comparisons", "pg_comparisons")
        ):
            raise ValueError(name)
        freq[name] = diffs
        subset = [r for r in result if r["key"] == k]
        higher = any(r["higher_fits"] and r["route_listed"] for r in subset)
        if higher:
            touched.update(diffs)
        coverage.append(
            {
                "key": k,
                "name": name,
                "lower_nM": float(p["new_low"]) * 1000,
                "higher_nM": float(p["new_high"]) * 1000,
                "two_growth_sources": bool(p["new_second_n"]),
                "reading": LABELS[name],
                "numeric": bool(subset),
                "both_some_oral": higher,
                "lists": len(yes),
                "picked": "|".join(sorted(yes)),
                "comparisons": len(diffs),
                "particle_comparisons": len(pdiff),
                "repeat_changed_by_generation": ("ParticleGAN repeat" in yes)
                != ("Measured substitute repeat" in yes),
                "first_changed_by_generation": ("ParticleGAN" in yes)
                != ("Measured substitute" in yes),
            }
        )
    save("fluid.csv", result, check)
    save("brain_plans.csv", coverage, check)
    print(
        len(result),
        len(touched),
        "comparisons involve a level with oral support",
        len(freq["nilotinib"] & freq["pindolol"]),
        "in common",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

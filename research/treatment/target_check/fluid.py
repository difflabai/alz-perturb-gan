"""Convert the published spinal fluid range without inferring a brain or free level."""

import argparse

import pandas as pd

from common import dump, read

URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13279477/"


def run(check):
    row = read("plan_check.csv").query("strict==1")
    if row.key.to_list() != ["CHEMBL941"] or row.gene.item() != "PDGFRB":
        raise ValueError("plan")
    m = read("../active_parent/parents.csv")
    mass = m.mass[m.key.eq(row.key.item())].item()
    obs = pd.DataFrame(
        {
            "name": "imatinib",
            "source": URL,
            "people": 10,
            "pairs": 32,
            "stat": ["min", "median", "max"],
            "total_ng_mL": [0.5, 8.7, 63.4],
            "mass": mass,
        }
    )
    obs["total_nM"] = 1000 * obs.total_ng_mL / mass
    for k in ("low", "high"):
        level = 1000 * row["new_" + k].item()
        obs[k + "_nM"] = level
        obs[k + "_reached"] = obs.total_nM >= level
    if obs.high_reached.any() or obs.low_reached.tolist() != [False, False, True]:
        raise ValueError("recheck text")
    dump("spinal_fluid.csv", obs, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

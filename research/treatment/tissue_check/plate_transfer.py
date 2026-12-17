"""Does a mean profile in the old cell line track the response in tissue?"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tissue import HERE, ROOT, STUDY, VIEWS, emit, opposite, read

sys.path.insert(0, str(ROOT / "individual_wells"))
from project import PLATE, matrix, treatment, views

# An added drug has a comparator that includes the background therapy.
PARENTS = {
    "copd": {
        "fluticasone propionate": "CHEMBL1473",
        "salmeterol": "CHEMBL1263",
        "budesonide": "CHEMBL1370",
    },
    "alz": {"bumetanide": "CHEMBL1072", "sildenafil": "CHEMBL192"},
    "osteo": {"denosumab": "CHEMBL1237023", "estradiol": "CHEMBL135"},
}


def inventory(check):
    tasks = read(HERE / "design.csv").query("scale == 'original'")
    l = read("individual_wells/levels.csv.gz")
    mat = read("available_peaks/material.csv")
    rows = []
    for r in tasks.itertuples():
        key = PARENTS[STUDY].get(r.drug, "")
        candidates = l[l.key.eq(key)]
        if not key:
            why = "combination or withdrawal"
        elif candidates.empty:
            why = "no matching listed series"
        else:
            audit = mat.loc[mat.key.eq(key)]
            if set(audit.decision) != {"consistent"} or set(candidates.name) != {
                r.drug
            }:
                raise ValueError("Material not verified")
            why = "compare"
        rows.append(
            {
                "key": r.key,
                "drug": r.drug,
                "parent": key,
                "levels": len(candidates),
                "repeated": int(candidates.plates.ge(2).sum()),
                "status": why,
            }
        )
    out = pd.DataFrame(rows)
    emit("links.csv", out, check)
    return out[out.status.eq("compare")]


def lab(cache, keys):
    c = read("repurpose/contrasts.csv.gz")
    w = read("individual_wells/well_scores.csv.gz")
    w = w[w.key.isin(keys)].copy().reset_index(drop=True)
    x = matrix(cache, "instances", w.sample_id, c.gene)
    plate, z = treatment(w, x, w.qc_pass.eq(1))
    saved = read("individual_wells/plates.csv.gz")
    saved = saved[saved.key.isin(keys)]
    q = plate.join(views(z, c)).set_index(PLATE).sort_index()
    pd.testing.assert_frame_equal(
        q[VIEWS], saved.set_index(PLATE).sort_index()[VIEWS], rtol=0, atol=1e-13
    )
    return c.gene, plate, z


def compare(cache, check):
    links = inventory(check)
    if links.empty:
        print("No listed series to compare")
        return
    genes, p, z = lab(cache, set(links.parent))
    g = read(HERE / "changes.csv.gz")
    rows = []
    for a in links.itertuples():
        delta = g[g.key.eq(a.key)].set_index("gene").delta.reindex(genes)
        mask = delta.notna().to_numpy()
        target = delta[mask].to_numpy()
        if mask.sum() < 0.8 * len(genes) or not target.std() > 0:
            raise ValueError("Thin profile")
        t = p[p.key.eq(a.parent)]
        largest = t.groupby("pert_dose").size()
        top = largest[largest.ge(2)].index.max()
        if len(largest) != a.levels or largest.ge(2).sum() != a.repeated:
            raise ValueError("Lost a concentration")
        for dose, b in t.groupby("pert_dose"):
            m = z[b.index][:, mask]
            if not np.isfinite(m).all():
                raise ValueError("Expression missing")
            cor = opposite(m.mean(axis=0), -target)[0]
            np.testing.assert_allclose(
                cor, np.corrcoef(m.mean(axis=0), target)[0, 1], rtol=0, atol=1e-12
            )
            leave = (
                opposite((m.sum(axis=0) - m) / (len(m) - 1), -target)[0]
                if len(m) > 1
                else np.array([np.nan])
            )
            rows.append(
                {
                    "key": a.key,
                    "drug": a.drug,
                    "parent": a.parent,
                    "level": dose,
                    "plates": len(m),
                    "genes": len(target),
                    "main": dose == top,
                    "correlation": cor,
                    "drop_min": leave.min(),
                    "drop_max": leave.max(),
                }
            )
    result = pd.DataFrame(rows)
    emit("transfer.csv", result, check)
    print(
        result.loc[
            result.main,
            ["key", "level", "plates", "correlation", "drop_min", "drop_max"],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    compare(**vars(p.parse_args()))

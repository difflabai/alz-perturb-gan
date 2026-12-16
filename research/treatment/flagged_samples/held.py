"""Open held measurements only after checking the prior prediction files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# isort: off
from comparison import KEY, STUDIES, output, read, sha, verify
from collect import REPOS
from measure import matrices, panels, passing
from project import group, views, project
from tables import growth
from other_views import axis
# isort: on


def lock():
    verify("INPUTS.sha256")
    verify("TRAINING.sha256")
    for file, h in json.loads(Path("freeze.json").read_text())["hashes"].items():
        if sha(file) != h:
            raise ValueError("Changed predictions: " + file)


def labels(data, d):
    root = REPOS[d]
    w, _c, x, _y, contrast = panels(data, d)
    u = w.role.eq("listed")
    is_pass = u & w.qc_pass.eq(1)
    averages, p, z = passing(w[is_pass], x[is_pass], contrast)
    fv = u & w.flagged & ~w.overlap
    selected = w[fv]
    pred = read("flagged.csv.gz")
    pred = pred[(pred.study == d) & pred.role.eq("listed")]
    t = averages.merge(
        pred[KEY + ["available", "projects"]], on=KEY, how="inner", validate="1:1"
    )
    if len(t) != pred.available.gt(0).sum() or not t.passing.eq(t.available).all():
        raise ValueError("Missing test")
    old = read(root / "individual_wells/levels.csv.gz")
    old = old[old.role.eq("listed") & old.plates.gt(0)].assign(study=d)
    merged = t.merge(old, on=KEY, validate="1:1")
    if len(merged) != len(t) or not merged.passing.eq(merged.plates).all():
        raise ValueError("Passing plate counts")
    for col, ref in [
        ("direct_x", "direct_y"),
        ("separate_x", "separate_y"),
        ("initial", "first"),
        ("rest", "later_direct"),
    ]:
        np.testing.assert_allclose(
            merged[col], merged[ref], atol=1e-12, rtol=0, equal_nan=True
        )
    # Remove entire source projects shared with any failed plate.
    test = p.merge(pred[KEY + ["projects"]], on=KEY, how="left", validate="m:1")
    eligible = np.array(
        [
            isinstance(r.projects, str) and r.project_code not in r.projects.split("|")
            for r in test.itertuples()
        ]
    )
    if eligible.any():
        sep, b = group(test, z, KEY, eligible)
        sep["unshared"] = project(b, contrast.direct.to_numpy())
        t = t.merge(sep, on=KEY, how="left", validate="1:1")
    else:
        t["unshared"] = np.nan
    cuts = read(root / "individual_wells/cutoffs.csv").set_index("view").cutoff
    t["cutoff"] = cuts["direct"]
    t["above"] = t.direct.gt(t.cutoff).astype(int)
    # Post-lock sensitivity only. Mix flagged and passing plates with equal weight.
    p2 = pd.concat(
        [p[KEY + ["rna_plate"]], selected[KEY + ["rna_plate"]]], ignore_index=True
    )
    if p2.duplicated().any():
        raise ValueError("Repeated RNA plate")
    add = p2.merge(pred[KEY], how="left", indicator=True, on=KEY)["_merge"].eq("both")
    q, v = group(p2, np.concatenate([z, x[fv]]), KEY, add)
    q = q.join(views(v, contrast, "all_"))
    if d in STUDIES:
        q["consistent"] = axis(v, contrast, d).consistent.astype(int)
    else:
        q["consistent"] = np.nan
    q = q.merge(
        pred[KEY + ["available", "flag_direct", "flag_separate", "n_flags"]],
        on=KEY,
        validate="1:1",
    )
    if len(q) != len(pred):
        raise ValueError("Different set of flags")
    q["plates"] = q.n_flags + q.available
    q["cutoff"] = cuts["direct"]
    q["pg_cutoff"] = cuts["separate"]
    q = growth(q, root, d == "copd")
    return t, q


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    lock()
    data = matrices(a.old, a.new)
    v = [labels(data, d) for d in REPOS]
    for f, items in zip(
        ["reference.csv", "sensitivity.csv.gz"], zip(*v, strict=True), strict=True
    ):
        output(f, pd.concat(items, ignore_index=True), a.check)

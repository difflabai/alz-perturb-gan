"""Post hoc negative controls for the apparent 10 out of 11 directional result."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import dad_eval as a
    from dad_eval import HERE, METHOD, OUT, publish, read, stamp
require_local(a)
FIELDS = [
    "x",
    "origin",
    "local",
    METHOD,
    "smooth_3000_22",
    "smooth_3000_251",
    "plain_3000",
    "smooth21_3000",
    "unpaired_3000",
]
OUTPUTS = ("directions", "cross_checks", "cross_summary")


def errors(v):
    d = v[v.role.eq("primary")]
    rows = []
    for k in FIELDS:
        diff = (d[k] - d.y).abs().groupby(d.key).mean()
        rows.append(
            {
                "method": k,
                "observations": len(d),
                "drugs": len(diff),
                "mae": diff.mean(),
                "positive": (d[k] > 0).sum(),
                "correct": (d[k] * d.y > 0).sum(),
                "tie": d[k].eq(0).sum(),
                "agrees_with_cognition": (np.sign(d[k]) == np.sign(d.x)).sum(),
            }
        )
    return pd.DataFrame(rows)


def pairs(t):
    z = t[t.role == "primary"].set_index("study", verify_integrity=True)
    rows = []
    for r in t[t.role != "primary"].to_dict("records"):
        study = r["study"]
        base = z.loc[study]
        if (
            r["placebo_id"] != base.placebo_id
            or r["visit"] != base.visit
            or r["active_id"] == base.active_id
        ):
            raise ValueError("Expected shared comparator")
        for k in FIELDS:
            y = r["y"] - base.y
            x = r[k] - base[k]
            rows.append(
                {
                    "study": study,
                    "kind": r["role"],
                    "arm": r["active_id"],
                    "drug": r["y_active"],
                    "other": base.y_active,
                    "method": k,
                    "forecast": x,
                    "observed": y,
                    "correct": x * y > 0,
                    "tie": x == 0,
                    "absolute_error": abs(x - y),
                }
            )
    out = pd.DataFrame(rows)
    summary = []
    for name, panel in [
        ("all", out),
        ("other strength", out[out.kind == "strength"]),
        ("extra active control", out[out.kind == "donepezil"]),
    ]:
        for key, g in panel.groupby("method", sort=False):
            summary.append(
                {
                    "sample": name,
                    "method": key,
                    "contrasts": len(g),
                    "trials": g.study.nunique(),
                    "correct": g.correct.sum(),
                    "tied": g.tie.sum(),
                    "incorrect": (~g.correct & ~g.tie).sum(),
                    "error_per_trial": g.groupby("study").absolute_error.mean().mean(),
                }
            )
    return out, pd.DataFrame(summary)


def run(check):
    if json.loads((OUT / "evaluation.json").read_bytes()) != a.receipt():
        raise ValueError("Unverified forecasts")
    t = read(OUT / "predictions.csv")
    for q, table in zip(OUTPUTS, [errors(t), *pairs(t)], strict=True):
        publish(OUT / (q + ".csv"), table, check)
    files = [
        HERE / "dad_directions.py",
        OUT / "evaluation.json",
        *[OUT / (k + ".csv") for k in OUTPUTS],
    ]
    publish(OUT / "directions.json", {k.name: stamp(k) for k in files}, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)

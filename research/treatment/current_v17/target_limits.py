"""After seeing the failures, apply identical input limits to observed-data controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import target_mix as b
require_local(b)
m, p, e, s, t, a = b.m, b.p, b.e, b.s, b.t, b.a
P = b.OUT
PATH = P / "check.json"
KEYS = ["bounds", "paired", "leverage"]
PAIRS = {
    "target": [
        ("target", "origin"),
        ("target", "nearby"),
        ("target", "measured"),
        ("target", "line_generated"),
        ("target", "clinical"),
        ("limited", "observed_limited"),
    ],
    "union": [
        ("both_mixed", "both_original"),
        ("both_mixed", "both_real"),
        ("both_limited", "both_mixed"),
        ("both_limited", "nearby"),
        ("both_limited", "origin_limited"),
        ("both_limited", "both_observed_limited"),
        ("both_limited", "limited"),
    ],
    "added": [
        ("target", "origin"),
        ("mixed", "line_generated"),
        ("limited", "observed_limited"),
    ],
    "shared": [("target", "structure_line"), ("structure_line", "structure_origin")],
}
REPS = 20000


def bound(real):
    lim = np.abs(real["z"][:, :-1]).max(axis=0)
    obs = p.line(real)[0]
    limited = p.line({**real, "query": np.clip(real["query"], -lim, lim)})[0]
    return obs, limited


def controls(x):
    rows = []
    for k in range(m.K):
        train, q = m.split(x, k)
        held = p.extend(q, k)
        tab = held[m.ID].copy()
        for name, column in [("origin", None), ("line_generated", "generated")]:
            item = t.encode(train, held, column)
            uncapped, capped = bound(item)
            tab[name] = uncapped
            tab[name + "_cap"] = capped
        rows.append(tab)
    return pd.concat(rows, ignore_index=True)


def combine(obs, x):
    data = obs.merge(controls(x), on=m.ID, validate="1:1", suffixes=("", "_check"))
    if len(data) != len(obs):
        raise ValueError("Check trial identities")
    mask = data.covered
    np.testing.assert_allclose(data.origin, data.origin_check, atol=1e-12)
    np.testing.assert_allclose(
        data.line_generated[mask], data.line_generated_check[mask], atol=1e-12
    )
    data["origin_limited"] = data.origin_cap
    data["observed_limited"] = data.line_generated_cap.where(mask, data.origin_limited)
    data["both_observed_limited"] = b.combine(
        data.observed_limited.where(mask), data.structure_line
    )
    np.testing.assert_allclose(
        data.both_observed_limited[~data.limited_clinical & ~data.limited_modifier],
        data.both_real[~data.limited_clinical & ~data.limited_modifier],
        atol=1e-12,
        equal_nan=True,
    )
    return data


def intervals(v):
    # Resample whole held families. Apply equal weight per drug within each sample.
    z = v.groupby("family", sort=True).delta.agg(["sum", "size"])
    if len(z) < 2:
        raise ValueError("No independent blocks for sensitivity")
    g = np.random.default_rng(221219)
    ids = g.integers(0, len(z), (REPS, len(z)))
    val = z["sum"].to_numpy()[ids].sum(1) / z["size"].to_numpy()[ids].sum(1)
    return np.quantile(val, [0.025, 0.975])


def compare(data):
    active = data[~data.external & data.union]
    groups = {
        "union": active,
        "target": active[active.covered],
        "shared": active[active.covered & active.structure],
        "added": active[active.new],
    }
    summaries = []
    details = []
    for panel, pairs in PAIRS.items():
        z = groups[panel]
        for left, right in pairs:
            unit = e.loss(z, [left, right]).join(
                z.groupby("key").agg(
                    family=("family", "first"),
                    drug=("drug", "first"),
                    trials=("trial", "size"),
                )
            )
            if not np.isfinite(unit[[left, right]].to_numpy()).all():
                raise ValueError("Missing method")
            unit["delta"] = unit[left] - unit[right]
            low, high = intervals(unit)
            groupsums = unit.groupby("family").delta.agg(["sum", "size"])
            differences = (unit.delta.sum() - groupsums["sum"]) / (
                len(unit) - groupsums["size"]
            )
            ext = unit.delta.abs().idxmax()
            summaries.append(
                {
                    "panel": panel,
                    "method": left,
                    "control": right,
                    "trials": len(z),
                    "drugs": len(unit),
                    "families": len(groupsums),
                    "error": unit[left].mean(),
                    "baseline": unit[right].mean(),
                    "change": unit.delta.mean(),
                    "lower": low,
                    "upper": high,
                    "closer": int((unit.delta < -1e-10).sum()),
                    "worse": int((unit.delta > 1e-10).sum()),
                    "tied": int(unit.delta.abs().le(1e-10).sum()),
                    "omission_min": differences.min(),
                    "omission_max": differences.max(),
                    "largest": unit.at[ext, "drug"],
                    "without_largest": unit.drop(index=ext).delta.mean(),
                }
            )
            details.append(
                unit.reset_index()
                .rename(columns={left: "model_error", right: "control_error"})
                .assign(panel=panel, method=left, control=right)
            )
    return pd.DataFrame(summaries), pd.concat(details, ignore_index=True)


def run(check):
    b.check_saved()
    data = combine(
        pd.read_csv(P / "comparisons.csv", float_precision="round_trip"), m.freeze()
    )
    base = data[
        m.ID
        + [
            "x",
            "y",
            "covered",
            "structure",
            "external",
            "limited_clinical",
            "limited_modifier",
            "origin",
            "origin_limited",
            "line_generated",
            "observed_limited",
            "both_real",
            "both_observed_limited",
            "both_mixed",
            "both_limited",
        ]
    ]
    files = [P / (k + ".csv") for k in KEYS]
    for file, value in zip(files, [base, *compare(data)], strict=True):
        a.publish(file, value, check)
    a.publish(
        PATH,
        {
            str(k.relative_to(p.HERE)): s.digest(k)
            for k in [Path(__file__), b.LOCK, *files]
        },
        check,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)

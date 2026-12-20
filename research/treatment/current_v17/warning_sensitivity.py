"""Unplanned checks on the fixed warnings. Never change a prediction or a choice."""

import argparse

import numpy as np
import pandas as pd

import warning_eval as ev
import warning_fit as fit
import warning_model as m
import warning_sources as s


def bone(t):
    a = (
        s.table(s.ROOT / "morphology/responses.csv")
        .set_index("number", verify_integrity=True)
        .loc[t.number]
    )
    if a.name.tolist() != t.name.to_list():
        raise ValueError("Source mismatch")
    y = a[["mts0", "mts14"]].to_numpy()
    np.testing.assert_array_equal(y, t[["mts0", "mts14"]].to_numpy())
    x = a[["mts0_low_both", "mts14_low_both"]].to_numpy()
    z = a[["mts0_high_both", "mts14_high_both"]].to_numpy()
    if not ((x < y) & (z > y)).all():
        raise ValueError("Plot bounds")
    return {
        "initial": y[:, 0] < 0.70,
        "day 14": y[:, 1] < 0.70,
        "low bars": x.min(1) < 0.70,
        "high bars": z.min(1) < 0.70,
        "60 percent": y.min(1) < 0.6,
        "80 percent": y.min(1) < 0.8,
        "ALP observed": t.flag.where(t.alp.notna()),
    }


def neural(t):
    p = s.ROOT.parents[1] / "paper_watch/drug_screen/results"
    a = s.table(p / "held_out_predictions.csv").set_index(
        ["parent", "cas"], verify_integrity=True
    )
    b = s.table(s.WIDE / "compounds.csv").set_index("key").loc[t.key]
    z = a.loc[pd.MultiIndex.from_arrays([b.smiles, b.code])]
    if not np.allclose(z.worst_viability, t.worst_viability, atol=1.0e-11, rtol=0):
        raise ValueError("Early reading mismatch")
    raw = (
        s.table(p / "confirmation_subset.csv")
        .set_index(["parent", "cas"], verify_integrity=True)
        .reindex(z.index)
    )
    later = (
        raw[["confirm_viability1", "confirm_viability2"]]
        .min(1, skipna=False)
        .reset_index(drop=True)
    )
    if not later.notna().equals(t.later.notna()):
        raise ValueError("Changed later rows")
    return {
        "both early": 2 * z.mean_viability.to_numpy() - z.worst_viability.to_numpy()
        < -1,
        "early below -2": z.worst_viability.to_numpy() < -2,
        "later subset": (later < -1).where(later.notna()),
        "A549 measured": t.flag.where(t["count"]),
    }


def lung(t):
    a = t[["donor1", "donor2a"]]
    return {
        "first donor": a.donor1 < -1.96,
        "second donor": a.donor2a < -1.96,
        "both donors": a.max(1) < -1.96,
        "either below -1": a.min(1) < -1,
    }


def review(t, q):
    parents = {"copd": lung, "osteo": bone, "alz": neural}[s.D](t)
    y = t.flag.to_numpy(int)
    codes = t.family.to_numpy()
    group = t.fold.to_numpy()
    x = q[m.NAMES].to_numpy()
    chosen = ev.top(t, x, m.N)
    z = t[["key", "name", "fold", "flag", "chosen"]].copy()
    out = []
    for key, flag in [
        ("original", t.flag),
        ("verified record", t.flag.where(t.strict)),
        ("any measured", t.flag.where(t["count"] | t.image | t.rna)),
        *parents.items(),
    ]:
        c = pd.Series(flag).astype(float)
        if c.shape != y.shape or not c.dropna().isin([0, 1]).all():
            raise ValueError("Invalid warning")
        z[key] = c
        seen = c.notna().to_numpy()
        values = c.fillna(-1).to_numpy()
        i, j = m.pairs(group, codes, values)
        if not (seen[i] & seen[j]).all():
            raise ValueError("Unknown used")
        score = (
            ev.orientation(x, i, j).mean(0) if len(i) else np.full(len(m.NAMES), np.nan)
        )
        out.append(
            pd.DataFrame(
                {
                    "check": key,
                    "n": int(seen.sum()),
                    "warnings": int(c.sum()),
                    "pairs": len(i),
                    "rule": m.NAMES,
                    "correct": score,
                    "known": seen.astype(int) @ chosen,
                    "found": (values == 1).astype(int) @ chosen,
                }
            )
        )
    return z, pd.concat(out, ignore_index=True)


def remove(t, q):
    """Drop one block AFTER selection. Weights remain unchanged."""
    df = s.table("weights.csv")
    raw = q[m.FEATURES].to_numpy(float)
    v = df[df.rule.eq(m.MAIN) & df.fraction.eq(1)].set_index(
        "fold", verify_integrity=True
    )
    coeff = v.loc[q.fold, m.FEATURES].to_numpy()
    weighted = raw * coeff
    np.testing.assert_allclose(weighted.sum(1), q[m.MAIN], atol=2e-12, rtol=2e-12)
    y = t.flag.to_numpy(int)
    i, j = m.pairs(t.fold.to_numpy(), t.family.to_numpy(), y)
    output = []
    for how, features in [
        ("all", []),
        ("remove chemistry", m.CHEM),
        ("remove image", m.LAB[:3]),
        ("remove RNA", [m.LAB[3]]),
        ("remove A549", m.LAB[4:]),
        ("remove CellGemma", m.CELL),
        ("remove generated profile", m.CELL[-2:]),
        ("remove measured inputs", m.LAB),
    ]:
        chosen = ~np.isin(m.FEATURES, features)
        score = weighted[:, chosen].sum(1)
        top = ev.top(t, score[:, None], m.N)[:, 0]
        if how == "all" and not np.array_equal(top, t.chosen):
            raise ValueError("Ties in reconstructed weights")
        output.append(
            {
                "check": how,
                "correct": ev.orientation(score, i, j).mean(),
                "found": int(y[top].sum()),
                "overlap": int((t.chosen & top).sum()),
            }
        )
    return pd.DataFrame(output)


def run(check):
    t, z = fit.frozen()
    q = z[z.fraction.eq(1)].sort_values("key").reset_index(drop=True)
    x = s.table("outcomes.csv")
    if (
        not x.key.equals(t.key)
        or not fit.labels(t.key).astype(bool).tolist() == x.flag.to_list()
    ):
        raise ValueError("Reordered rows")
    values, summary = review(x, q)
    for name, u in [
        ("alternate_calls.csv", values),
        ("sensitivity.csv", summary),
        ("removed.csv", remove(x, q)),
    ]:
        s.save(name, u, check)
    print(s.D, len(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

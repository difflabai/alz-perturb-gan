"""Recreate locked RNA forecasts, then grade same-dose identification and ten choices."""

import argparse
import sys

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_fit as f
    import calibration_read as lab
    from calibration_core import (
        CHEM,
        HERE,
        KEYS,
        MAIN,
        MEAN,
        MUST,
        ROOT,
        ROUND,
        SCALAR,
        SEED,
        D,
        K,
        P,
        digest,
        emit,
        stamp,
    )
with local_imports():
    sys.path.insert(0, str(ROOT.parents[1]))
    from research import score as shared
require_local(lab, f)
if shared.Path(shared.__file__).resolve() != ROOT.parent / "score.py":
    raise ValueError("Wrong round scorer")
BOOT = 10000
SELF = "Exact"
REPEAT = "Repeat"
RAW = "Raw "
COLUMNS = [k for k in KEYS if k != SCALAR] + [REPEAT, SELF]


def credits(x, y, i, j):
    if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid arrays")
    # Subtract actual paired vectors before dot products. Avoid spurious
    # signs on nearly identical predictions for the amount and mean rules.
    out = []
    for ix in range(0, len(i), 100):
        a = i[ix : ix + 100]
        b = j[ix : ix + 100]
        d = x[a] - x[b]
        obs = y[a] - y[b]
        margin = np.einsum("ij,ij->i", d, obs)
        scale = (
            np.linalg.norm(x[a], axis=1) + np.linalg.norm(x[b], axis=1)
        ) * np.linalg.norm(obs, axis=1)
        out.append(
            np.where(np.abs(margin) <= 1e-13 * scale, 0.5, (margin > 0).astype(float))
        )
    return np.concatenate(out)


def pairs(t, idx):
    q = t.iloc[idx]
    i, j = np.triu_indices(len(q), 1)
    eligible = (q.family.to_numpy()[i] != q.family.to_numpy()[j]) & (
        q.um.to_numpy()[i] == q.um.to_numpy()[j]
    )
    i, j = i[eligible], j[eligible]
    if len(i) < 1 or q.block.nunique() != 1:
        raise ValueError("Wrong test block")
    u = pd.DataFrame(
        {
            "block": q.block.iloc[0],
            "um": q.um.to_numpy()[i],
            "left": q["sample"].to_numpy()[i],
            "right": q["sample"].to_numpy()[j],
            "fam_left": q.family.to_numpy()[i],
            "fam_right": q.family.to_numpy()[j],
        }
    )
    return u, i, j


def assess(args):
    t0, assay, h, _, orders = f.frozen()
    t, g, axis, views, y, reps = f.load(args)
    pd.testing.assert_frame_equal(t, t0, check_exact=True, check_dtype=False)
    pd.testing.assert_frame_equal(
        f.assay_info(g, axis, views, y, reps), assay, check_exact=True
    )
    digests = h.set_index(["block", "fraction", "method"], verify_integrity=True)
    tables = {}
    metrics = []
    for block, frac, tr, te, method, x, z, _ in f.fit_all(t, axis, views, y):
        row = digests.loc[(block, frac, method)]
        if (
            row.output_sha != digest(x if x is not None else z)
            or row.training_sha != digest(y[tr])
            or row.score_sha != digest(z)
        ):
            raise ValueError("Prediction changed")
        if method == SCALAR:
            continue
        tag = block, frac
        if tag not in tables:
            u, i, j = pairs(t, te)
            u["fraction"] = frac
            u[SELF] = credits(y[te], y[te], i, j)
            u[REPEAT] = np.mean([credits(a[te], b[te], i, j) for a, b in reps], axis=0)
            if not u[SELF].eq(1).all():
                raise ValueError("Indistinguishable observations")
            tables[tag] = (u, i, j)
        u, i, j = tables[tag]
        u[method] = credits(x, y[te], i, j)
        if method in {MEAN, "Amount"} and not u[method].eq(0.5).all():
            raise ValueError("Easy tie failed")
        # Raw signed probabilities have different units. Never compare their
        # unscaled squared error against log expression measurements.
        mse = np.nan if method.startswith(RAW) else np.mean((x - y[te]) ** 2)
        loss = np.mean((y[tr].mean(0) - y[te]) ** 2)
        metrics.append(
            {
                "block": block,
                "fraction": frac,
                "method": method,
                "mse": mse,
                "baseline": loss,
                "relative": mse / loss,
            }
        )
    data = pd.concat([v[0] for v in tables.values()], ignore_index=True)
    if data[COLUMNS].isna().any().any():
        raise ValueError("Missing comparison")
    labels = lab.observations(t)
    final = orders.merge(labels, on="id", how="left", validate="m:1")
    if final.outcome.isna().any():
        raise ValueError("Unscored")
    return labels, final, data, pd.DataFrame(metrics)


def weights(t, n=BOOT):
    fam = pd.Index(sorted(t.family.unique()))
    if len(fam) < 2 or "" in fam:
        raise ValueError("Missing family")
    w = np.random.default_rng(SEED).exponential(size=(n, len(fam)))
    return fam, np.vstack([np.ones(len(fam)), w])


def by_family(w, idx, n):
    ids = w[0].get_indexer(idx)
    if min(ids) < 0:
        raise ValueError("Unknown family")
    return w[1][n][:, ids]


def sequence(t, w):
    # Each dose group receives equal weight in the brain comparison only.
    seq = []
    for _, block in t.groupby("block"):
        part = []
        groups = block.groupby("um") if D == "alz" else [("all", block)]
        for _, q in groups:
            v = q[COLUMNS].to_numpy(float)
            raw = []
            for k in range(0, len(w[1]), 250):
                s = slice(k, k + 250)
                a = by_family(w, q.fam_left, s) * by_family(w, q.fam_right, s)
                raw.append((a @ v) / a.sum(1, keepdims=True))
            part.append(np.vstack(raw))
        seq.append(np.mean(part, 0))
    if len(seq) != 2:
        raise ValueError("Missing block")
    return seq


def interval(a):
    if not np.isfinite(a).all():
        raise ValueError("Invalid draws")
    return np.quantile(a[1:], [0.025, 0.975])


def matching(data, w):
    out = []
    for f1, t in data.groupby("fraction"):
        # Use intervals on full training only. Keep both block estimates throughout.
        draw = w if f1 == 1 else (w[0], w[1][:1])
        first, second = sequence(t, draw)
        v = (first + second) / 2
        base = v[:, COLUMNS.index(MAIN)]
        for j, k in enumerate(COLUMNS):
            lo, hi = interval(v[:, j]) if f1 == 1 else (np.nan, np.nan)
            diff = base - v[:, j]
            a, b = interval(diff) if f1 == 1 else (np.nan, np.nan)
            out.append(
                {
                    "method": k,
                    "fraction": f1,
                    "pairs": len(t),
                    "compared": len(set(t.left) | set(t.right)),
                    "first": first[0, j],
                    "second": second[0, j],
                    "accuracy": v[0, j],
                    "low": lo,
                    "high": hi,
                    "gain": diff[0],
                    "gain_low": a,
                    "gain_high": b,
                }
            )
    return pd.DataFrame(out)


def change(main, other, w):
    if not main.id.is_unique or not other.id.is_unique:
        raise ValueError("Repeated slots")
    x = main.sort_values("id").reset_index(drop=True)
    y = other.sort_values("id").reset_index(drop=True)
    fields = ["id", "key", "block", "family", "outcome"]
    if not x[fields].equals(y[fields]):
        raise ValueError("Unpaired")
    hit = x.outcome.eq("pass")
    miss = x.outcome.eq("unknown")
    own = x.picked & ~y.picked
    rival = y.picked & ~x.picked
    shared = x.picked & y.picked
    delta = (own.astype(int) - rival.astype(int)) * hit
    draws = np.zeros(len(w[1]))
    diffs = []
    for _, q in x.loc[x.picked | y.picked].groupby("block"):
        z = by_family(w, q.family, slice(None))
        change = delta.loc[q.index].to_numpy()
        draws += (z @ change) * len(q) / z.sum(1)
        diffs.append(int(change.sum()))
    if len(diffs) != 2 or abs(draws[0] - delta.sum()) > 1e-10:
        raise ValueError("Wrong lists")
    lo, hi = interval(draws)
    return {
        "shared": int(shared.sum()),
        "our_only_hits": int((own & hit).sum()),
        "other_only_hits": int((rival & hit).sum()),
        "gain": int(delta.sum()),
        "min_gain": int(delta.sum() - (rival & miss).sum()),
        "max_gain": int(delta.sum() + (own & miss).sum()),
        "first_gain": diffs[0],
        "second_gain": diffs[1],
        "low": lo,
        "high": hi,
    }


def tally(final, w):
    metrics = []
    comparisons = []
    for frac, subset in final.groupby("fraction"):
        main = subset[subset.method.eq(MAIN)]
        for name, x in subset.groupby("method"):
            picks = x[x.picked]
            if (
                len(picks) != 2 * K
                or not picks.id.is_unique
                or not picks.groupby("block").size().eq(K).all()
            ):
                raise ValueError("Different budget")
            yes = picks[picks.outcome.eq("pass")]
            blocks = sorted(x.block.unique())
            corr = []
            for _, z in x.groupby("block"):
                corr.append(
                    z.score.corr(z.target, method="spearman")
                    if z.score.nunique() > 1 and z.target.nunique() > 1
                    else np.nan
                )
            metrics.append(
                {
                    "fraction": frac,
                    "method": name,
                    "choices": len(x),
                    "total_hits": int(x.outcome.eq("pass").sum()),
                    "picked": len(picks),
                    "unique_parents": picks.key.nunique(),
                    "hits": len(yes),
                    "unknown": int(picks.outcome.eq("unknown").sum()),
                    "hit_families": yes.family.nunique(),
                    "first_hits": int(yes.block.eq(blocks[0]).sum()),
                    "second_hits": int(yes.block.eq(blocks[1]).sum()),
                    "first_order": corr[0],
                    "second_order": corr[1],
                    "mean_order": np.mean(corr),
                }
            )
            if frac == 1:
                comparisons.append(dict(versus=name, **change(main, x, w)))
    return pd.DataFrame(metrics), pd.DataFrame(comparisons)


def decision(tally, links, match):
    k = tally[tally.fraction.eq(1)].set_index("method", verify_integrity=True)
    z = links.set_index("versus", verify_integrity=True).loc[MUST]
    g = match[match.fraction.eq(1)].set_index("method", verify_integrity=True)
    row = g.loc[MAIN]
    test1 = (
        z.min_gain.ge(2).all()
        and z.low.gt(0).all()
        and z.first_gain.ge(0).all()
        and z.second_gain.ge(0).all()
        and k.loc[MAIN, "hit_families"] >= k.loc[MUST, "hit_families"].max()
    )
    test2 = (
        row.accuracy > 0.60
        and row.low > 0.5
        and min(row["first"], row["second"]) > 0.5
        and g.loc[MUST, "gain_low"].gt(0).all()
    )
    return {"repeat_selection": bool(test1), "learned_identification": bool(test2)}


def run(a):
    labels, final, data, errors = assess(a)
    w = weights(final)
    match = matching(data, w)
    totals, paired = tally(final, w)
    gate = decision(totals, paired, match)
    per_dose = data.groupby(["block", "um", "fraction"])[COLUMNS].mean()
    per_dose.insert(0, "pairs", data.groupby(["block", "um", "fraction"]).size())
    outcome = ROUND / "outcomes.csv"
    emit(outcome, labels[["id", "outcome"]].sort_values("id"), a.check)
    scores = shared.score(f.picks(final), shared.read_outcomes(outcome))
    tab = totals[totals.fraction.eq(1)].set_index("method", verify_integrity=True)
    for result in scores:
        rec = tab.loc[result["method"]]
        if rec.hits != result["hits"] or rec.unknown != result["unresolved"]:
            raise ValueError("Round mismatch")
    out = {
        "labels.csv": labels,
        "picks.csv.gz": final[final.picked],
        "pairs.csv.gz": data,
        "amounts.csv": per_dose.reset_index(),
        "summary.csv": totals,
        "paired.csv": paired,
        "recognition.csv": match,
        "errors.csv": errors,
        "decision.json": gate,
    }
    for key, value in out.items():
        emit(P / key, value, a.check)
    src = [
        f.LOCK,
        *lab.SOURCES,
        ROOT.parent / "score.py",
        outcome,
        HERE / "calibration_eval.py",
        HERE / "calibration_read.py",
        *(P / k for k in out),
    ]
    emit(
        P / "evaluation.json",
        {str(path.relative_to(ROOT.parent)): stamp(path) for path in src},
        a.check,
    )
    print(gate)
    print(
        tab.loc[
            [MAIN, CHEM, *MUST[1:]],
            ["hits", "first_hits", "second_hits", "hit_families", "mean_order"],
        ]
    )
    print(
        match[match.fraction.eq(1) & match.method.isin([MAIN, *MUST, REPEAT])][
            ["method", "accuracy", "low", "high", "gain_low"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    f.source.arguments(p)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())

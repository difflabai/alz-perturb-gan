"""Identify drug pairs using measured or predicted RNA, without fitting on a held family."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_eval as earlier
    import inverse_rank as rank
    from calibration_core import HERE, ROOT, SEED, D, digest, emit, read, stamp
    from inverse_model import P, Retrieval
require_local(rank, earlier)
f = earlier.f
CHECKS = P / "recognition.json"
AW = "Measured RNA"
PG = "Generated input"
CONTROL = "Assay controls"
BASE = "Chemistry"
FITTED = "Calibrated"
FORWARD = "Forward"
ALL = [
    AW,
    PG,
    "Measured input",
    "Compressed input",
    CONTROL,
    "Tissue",
    FITTED,
    BASE,
    FORWARD,
    "Repeat",
    "Blank",
]
RAW = {
    "ParticleGAN": PG,
    "Measured": "Measured input",
    "Compressed": "Compressed input",
    "Vehicle": CONTROL,
    "Tissue": "Tissue",
}
FIT = {earlier.MAIN: FITTED, earlier.CHEM: BASE}
LINCS = ROOT / "wider_tests/vectors.csv.gz"
N = 10000


def identify(scores, i, j):
    if scores.shape[0] != scores.shape[1] or not np.isfinite(scores).all():
        raise ValueError("Wrong order")
    same = scores[i, i] + scores[j, j]
    swap = scores[i, j] + scores[j, i]
    return np.where(same == swap, 0.5, (same > swap).astype(float))


def matrix(net, values, g, panel, tag):
    keys = pd.Index(panel.key.drop_duplicates())
    out = net.predict(values, g, keys, tag)
    if len(out) != len(panel):
        raise ValueError("Wrong number of responses")
    return out[:, keys.get_indexer(panel.key)]


def bridge(net, t):
    z = (
        t[t.panel.eq("near") & t.fraction.eq(1) & t.method.eq(rank.MIX)]
        .sort_values("key")
        .copy()
    )
    y = (
        read(LINCS)
        .query("pool=='near'")
        .drop(columns="pool")
        .set_index("key", verify_integrity=True)
        .loc[z.key]
    )
    if y.shape != (len(z), 978):
        raise ValueError("Changed LINCS shape")
    m = matrix(net, y.to_numpy(), y.columns, z, "LINCS")
    i, j = np.triu_indices(len(z), 1)
    f = z.family.to_numpy()
    ok = f[i] != f[j]
    i, j = i[ok], j[ok]
    coverage = {
        "pairs": len(i),
        "parents": len(z),
        "families": z.family.nunique(),
        "correct": identify(m, i, j).mean(),
        "backwards": identify(-m, i, j).mean(),
    }
    controls = matrix(net, -y.to_numpy(), y.columns, z, "Reversed LINCS")
    coverage["opposite"] = identify(controls, i, j).mean()
    details = z[["key", "name", "family"]].copy()
    own = np.diag(m)[:, None]
    details["rank"] = 1 + (m > own).sum(1) + ((m == own).sum(1) - 1) * 0.5
    # A reduction over molecule families avoids a 10,000 by all-pairs allocation.
    fam, ids = np.unique(f, return_inverse=True)
    values = identify(m, i, j)
    hits = np.zeros((len(fam), len(fam)))
    total = hits.copy()
    np.add.at(total, (ids[i], ids[j]), 1)
    np.add.at(hits, (ids[i], ids[j]), values)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(N // 250):
        w = rng.exponential(size=(250, len(fam)))
        samples.extend(((w @ hits) * w).sum(1) / ((w @ total) * w).sum(1))
    coverage["low"], coverage["high"] = np.quantile(samples, [0.025, 0.975])
    return coverage, details


def assay(net, choices, args):
    t0, assay, h, _, _ = f.frozen()
    t, g, axis, views, y, reps = f.load(args)
    pd.testing.assert_frame_equal(t, t0, check_exact=True, check_dtype=False)
    pd.testing.assert_frame_equal(
        f.assay_info(g, axis, views, y, reps), assay, check_exact=True
    )
    keep = t.key.isin(net.groups.index)
    subset = t[keep]
    eligible = choices[
        choices.panel.eq("rna") & choices.method.eq(rank.MIX) & choices.fraction.eq(1)
    ]
    if set(subset.id) != set(eligible.id) or len(subset) != rank.EXPECTED[D][2]:
        raise ValueError("Changed panel")
    idx = np.flatnonzero(keep)
    inv = {r: i for i, r in enumerate(idx)}
    raw = {
        name: matrix(net, v[idx], g, subset, name)
        for name, v in [
            (AW, y),
            *[(title, views[method]) for method, title in RAW.items()],
        ]
    }
    digests = h.set_index(["block", "fraction", "method"], verify_integrity=True)
    tables = {}
    for block, frac, tr, te, method, x, z, _ in f.fit_all(t, axis, views, y):
        if method not in FIT:
            continue
        row = digests.loc[(block, frac, method)]
        if (
            row.output_sha != digest(x)
            or row.training_sha != digest(y[tr])
            or row.score_sha != digest(z)
        ):
            raise ValueError("Changed calibrated prediction")
        mask = keep.to_numpy()[te]
        q = te[mask]
        key = block, frac
        if key not in tables:
            u, i, j = earlier.pairs(t, q)
            u["fraction"] = frac
            u["Repeat"] = np.mean(
                [earlier.credits(a[q], b[q], i, j) for a, b in reps], axis=0
            )
            u["Blank"] = 0.5
            a = np.array([inv[r] for r in q])
            for k, v in raw.items():
                u[k] = identify(v, a[i], a[j])
            tables[key] = (u, i, j)
        u, i, j = tables[key]
        if method == earlier.MAIN:
            u[FORWARD] = earlier.credits(x[mask], y[q], i, j)
        m = matrix(net, x[mask], g, t.iloc[q], f"{block} {frac} {method}")
        u[FIT[method]] = identify(m, i, j)
    data = pd.concat([u for u, _, _ in tables.values()], ignore_index=True)
    if (
        data[ALL].isna().any().any()
        or data.duplicated(["left", "right", "fraction"]).any()
    ):
        raise ValueError("Unpaired drugs")
    return subset, data


def summarize(t, rows):
    fam, w = earlier.weights(t, N)
    out = []
    for frac, frame in rows.groupby("fraction"):
        parts = []
        for block, b in frame.groupby("block"):
            slices = []
            for _, q in b.groupby("um") if D == "alz" else [("all", b)]:
                left, right = [fam.get_indexer(q[k]) for k in ("fam_left", "fam_right")]
                if (left == right).any() or min(left.min(), right.min()) < 0:
                    raise ValueError("Paired family leak")
                values = q[ALL].to_numpy()
                rep = []
                for z in range(0, len(w), 250):
                    weights = w[z : z + 250][:, left] * w[z : z + 250][:, right]
                    rep.append((weights @ values) / weights.sum(1, keepdims=True))
                slices.append(np.vstack(rep))
            parts.append(np.mean(slices, 0))
        if len(parts) != 2:
            raise ValueError("Missing block")
        both = np.mean(parts, 0)
        for j, name in enumerate(ALL):
            v = both[:, j]
            diff = v - both[:, ALL.index(FORWARD)]
            low, high = earlier.interval(v)
            gl, gh = earlier.interval(diff)
            out.append(
                {
                    "fraction": frac,
                    "method": name,
                    "accuracy": v[0],
                    "first": parts[0][0, j],
                    "second": parts[1][0, j],
                    "low": low,
                    "high": high,
                    "gain": diff[0],
                    "gain_low": gl,
                    "gain_high": gh,
                    "pairs": len(frame),
                    "compared": len(set(frame.left) | set(frame.right)),
                }
            )
    return pd.DataFrame(out)


def run(args):
    choices = rank.frozen()
    net = Retrieval(args.weights)
    t, pairs = assay(net, choices, args)
    summary = summarize(t, pairs)
    lincs, details = bridge(net, choices)
    files = [HERE / "inverse_match.py", rank.LOCK, LINCS, HERE / "calibration_eval.py"]
    for name, value in [
        ("pairs.csv.gz", pairs),
        ("recognition.csv", summary),
        ("recognition_inputs.json", net.audit),
        ("check.csv", pd.DataFrame([lincs])),
        ("lincs.csv", details),
    ]:
        dest = P / name
        emit(dest, value, args.check)
        files.append(dest)
    emit(CHECKS, {str(k.relative_to(ROOT.parent)): stamp(k) for k in files}, args.check)
    print(D, len(t), lincs)
    print(
        summary[summary.fraction.eq(1)][
            ["method", "accuracy", "first", "second"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    f.source.arguments(p)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())

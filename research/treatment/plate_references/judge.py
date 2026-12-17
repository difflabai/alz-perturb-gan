"""Match locked predictions to the withheld side-by-side results and compare methods."""

import argparse
import json

import numpy as np
import pandas as pd

from catalog import (
    FEATURES,
    HERE,
    SEEDS,
    STUDY,
    digest,
    inventory,
    panel,
    save,
    signals,
)
from inputs import io, relevant, weights

PICKS = [f"ParticleGAN 1200 / {s}" for s in SEEDS]
SIMPLE = ["Raw", "Solvent"]
BENCH = SIMPLE + ["Technical ridge", "Full ridge"]
CHECK = BENCH + [
    "Reference",
    "Both",
    "Direct references",
    "Measured ridge",
    *PICKS,
    "Other cells",
    "CellGemma measured",
    "CellGemma generated",
]
MARGINS = FEATURES[:10]
DRAWS = 2000
AXES = ["family", "target", "all plates"]
LEVELS = ["10", "lower", "blood", "growth in blood"]


def count(t):
    out = {
        "pairs_at_level": len(t),
        "pairs": len(t.drop_duplicates(["left", "right"])),
        "drugs": len(set(t.left) | set(t.right)),
        "families": len(set(t.left_family) | set(t.right_family)),
        "levels": t.dose.nunique(),
        "sources": len(set(t.a) | set(t.b)),
        "direct": int(t.direct.gt(0).sum()),
        "median_direct": float(t.direct.median()) if len(t) else None,
        "median_component": float(t.plates.median()) if len(t) else None,
    }
    if "held" in t:
        out["targets"] = t.held.nunique()
        out["one_shared"] = int(t.shared.eq(1).sum())
    return out


def subsets(t):
    groups = {
        "10": t.dose.eq(10),
        "lower": t.dose.lt(10),
        "blood": t.fit,
        "growth in blood": t.fit & t.clear,
        "blood below 10": t.fit & t.dose.lt(10),
        "growth in blood below 10": t.fit & t.clear & t.dose.lt(10),
    }
    for base in LEVELS:
        for sub, flag in {
            "with direct": t.direct.gt(0),
            "no direct": t.direct.eq(0),
            "growth": t.clear,
        }.items():
            if base == "growth in blood" and sub == "growth":
                continue
            groups[base + " / " + sub] = groups[base] & flag
        if "held" in t:
            for sub, flag in {
                "one shared": t.shared.eq(1),
                "positions changed": t.moved,
                "projects changed": t.different,
                "exclusive sources": t.exclusive,
                "one shared and moved": t.shared.eq(1) & t.moved,
                "projects and positions changed": t.moved & t.different,
            }.items():
                groups[base + " / " + sub] = groups[base] & flag
    return groups


def unblind():
    lock = json.loads((HERE / "lock.json").read_text())
    if lock["study"] != STUDY or any(
        digest(p) != sha for p, sha in lock["files"].items()
    ):
        raise ValueError("Broken lock")
    a = io("pairs")
    p = io("predictions").set_index("row")
    x = io("inputs").loc[p.index, MARGINS]
    t = a.loc[p.index]
    if (
        not t.index.equals(a.index[a.fold.eq(-1)])
        or not p.isin([-1, 0, 1]).all().all()
        or not np.array_equal(np.sign(x), p[MARGINS])
    ):
        raise ValueError("Locked rows changed")
    layout = inventory(panel(), False)
    raw = signals(layout, False, relevant(t, [("left", "held"), ("right", "held")]))
    y = np.array(
        [
            raw[r.left, r.dose, r.held] - raw[r.right, r.dose, r.held]
            for r in t.itertuples()
        ]
    )
    if not np.isfinite(y[:, 0]).all():
        raise ValueError("Missing outcome")
    t = t.copy()
    t["original"] = y[:, 0]
    t["adjusted"] = y[:, 2]
    return t, p, x


def simulated(t, w, z, axis, n_draws=DRAWS):
    """Reweight the original equal-drug contributions jointly within a draw."""
    if axis == "family":
        c = ["left_family", "right_family"]
    elif axis == "target":
        c = ["held"]
    elif axis == "all plates":
        c = ["held", "a", "b"]
    else:
        raise ValueError(axis)
    units, xx = np.unique(t[c].to_numpy().ravel(), return_inverse=True)
    codes = np.sort(xx.reshape(len(t), len(c)), axis=1)
    groups, ids = np.unique(codes, axis=0, return_inverse=True)
    mat = np.zeros((len(groups), z.shape[1] + 1))
    np.add.at(mat, ids, w[:, None] * np.c_[z, np.ones(len(w))])
    rng = np.random.default_rng(1712)
    chunks = []
    for start in range(0, n_draws, 100):
        factors = rng.exponential(size=(min(100, n_draws - start), len(units)))
        mass = factors[:, groups[:, 0]]
        for ix in range(1, len(c)):
            mass *= factors[:, groups[:, ix]]
        q = mass @ mat
        chunks.append(q[:, :-1] / q[:, [-1]])
    return np.vstack(chunks)


def deltas(s):
    simple = np.max(s[:, :2], axis=1)
    strong = np.max(s[:, : len(BENCH)], axis=1)
    for j, name in enumerate(CHECK):
        yield name, "chance", s[:, j] - 0.5
        if name not in SIMPLE:
            yield name, "simple", s[:, j] - simple
        if name not in BENCH:
            yield name, "including ridge", s[:, j] - strong


def compare(t, w, z, exact, summary):
    cols = z[CHECK].to_numpy()
    points = exact[CHECK].to_numpy()
    rec = []
    for axis in AXES:
        all_scores = np.vstack([points, simulated(t, w, cols, axis)])
        for name, base, est in deltas(all_scores):
            lo, hi = np.quantile(est[1:], [0.025, 0.975])
            rec.append(
                dict(
                    **summary,
                    axis=axis,
                    method=name,
                    against=base,
                    gap=est[0],
                    low=lo,
                    high=hi,
                    meets_axis=summary["enough"] and est[0] >= 0.02 and lo > 0,
                )
            )
    return rec


def evaluate(check=False):
    a, p, x = unblind()
    save(
        "hidden.csv.gz",
        a[["original", "adjusted"]].rename_axis("row").reset_index(),
        check,
    )
    empty = io("unpaired")
    coverage = []
    for typ, t in (("unpaired", empty), ("checked", a)):
        for scope, f in subsets(t).items():
            coverage.append(dict(kind=typ, scope=scope, **count(t.loc[f])))
    save("reach.csv", pd.DataFrame(coverage), check)
    results = []
    ranges = []
    for scope, f in subsets(a).items():
        for label in ["original", "adjusted"]:
            t = a[f & a[label].notna()]
            if t.empty:
                continue
            obs = t[label]
            w = weights(t)
            y = np.sign(obs)
            z = 0.5 + 0.5 * p.loc[t.index].mul(y, axis=0)
            scores = z.mul(w, axis=0).sum() / w.sum()
            mae = x.loc[t.index].sub(obs, axis=0).abs().mul(w, axis=0).sum() / w.sum()
            size = count(t)
            enough = bool(
                size["drugs"] >= 30 and size["targets"] >= 10 and y.min() < 0 < y.max()
            )
            meta = dict(
                scope=scope,
                outcome=label,
                **size,
                left_higher=int((y > 0).sum()),
                right_higher=int((y < 0).sum()),
                enough=enough,
            )
            for method, score in scores.items():
                results.append(
                    dict(
                        **meta,
                        method=method,
                        correct=score,
                        mean_absolute_error=mae.get(method, None),
                    )
                )
            if scope in LEVELS or (
                scope
                in (
                    "10 / one shared",
                    "10 / projects changed",
                    "10 / positions changed",
                    "10 / exclusive sources",
                    "10 / no direct",
                    "lower / one shared",
                    "blood / one shared",
                    "blood / positions changed",
                    "blood below 10",
                )
                and label == "original"
            ):
                ranges.extend(compare(t, w, z, scores, meta))
            if label == "original" and scope in LEVELS:
                print(
                    STUDY,
                    scope,
                    size["drugs"],
                    size["targets"],
                    scores[
                        [
                            "Raw",
                            "Solvent",
                            "Reference",
                            "Both",
                            "Technical ridge",
                            "Full ridge",
                            *PICKS,
                        ]
                    ]
                    .round(4)
                    .to_list(),
                )
    save("agreement.csv", pd.DataFrame(results), check)
    save("ranges.csv", pd.DataFrame(ranges), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    evaluate(parser.parse_args().check)

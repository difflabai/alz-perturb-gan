"""Fit the comparison using only the training families' amyloid and survival labels."""

import argparse
import gzip
import json

import numpy as np
import pandas as pd

import amyloid_data as a
from amyloid_data import ROOT, ROUND, fit, m, s

ALPHA = m.FRACTIONS
MAIN = m.MAIN
CUT = {
    "all": [],
    "no tau or ATP": [6, 7],
    "no CellGemma": list(range(8, 16)),
    "no generated": [14, 15],
}
SEARCH = [
    MAIN,
    *m.SEPARATE,
    "Original best",
    "Example mean",
    "Random search",
    "Local search",
    "Ridge",
]
SUPPORT = [
    "Lab and chemistry",
    "Tau and ATP margin",
    "Tau only",
    "ATP only",
    "Other cell counts",
    "Five neighbors",
    "Earlier network",
    "Three neighbors",
    "Survival neighbors",
    "Chemistry ridge",
    "Random",
]
PREDICTORS = [*SEARCH, *(arm for arm in CUT if arm != "all"), *SUPPORT]
FITS = ROOT / "models"


def label(arm, rule):
    return rule if arm == "all" else arm if rule == MAIN else f"{arm} / {rule}"


def five(sim, parents, y):
    # Similarity-weighted vote. Resolve exact similarity ties by canonical smiles
    # as in the archived amyloid screen. The final shortlist uses key order.
    order = np.argsort(np.asarray(parents), kind="stable")
    if len(order) < 5 or sim.shape[1] != len(y) or len(order) != len(y):
        raise ValueError("Five neighbors")
    ix = order[np.argsort(-sim[:, order], axis=1, kind="stable")[:, :5]]
    v = np.take_along_axis(sim, ix, axis=1)
    w = v.sum(1)
    return np.divide(
        (v * y[ix]).sum(1), w, out=np.full(len(w), float(y.mean())), where=w > 0
    )


def controls(t, study, v, tr, te, train, x, z):
    y = train.joint.to_numpy(float)
    sim = study.kernels[1][np.ix_(te, tr)]
    result = {
        "Lab and chemistry": m.linear(x[:, :8], y, z[:, :8]),
        "Tau and ATP margin": v.margin.iloc[te].to_numpy(float),
        "Tau only": -v[a.TAU].iloc[te].to_numpy(float),
        "ATP only": v[a.ATP].iloc[te].to_numpy(float),
        "Other cell counts": z[:, 4:6].mean(1),
        "Five neighbors": five(sim, t.parent.iloc[tr], y),
        "Earlier network": v.network.iloc[te].to_numpy(float),
        "Three neighbors": m.neighbors(sim) @ y,
        "Survival neighbors": m.neighbors(sim) @ train.survival.to_numpy(float),
        "Chemistry ridge": m.ridge(study.kernels[1], tr, y, te),
        "Random": np.random.default_rng(m.SEED + 1).uniform(-1, 1, len(t))[te],
    }
    if set(result) != set(SUPPORT):
        raise ValueError("Missing comparator")
    return result


def masked(x, z, arm):
    u = x.copy()
    v = z.copy()
    u[:, CUT[arm]] = 0
    v[:, CUT[arm]] = 0
    return u, v


def slot(group, fraction, arm):
    idx = list(CUT).index(arm)
    return FITS / f"part-{group}-{int(fraction * 100)}-{idx}.json.gz"


def arm_fit(group, fraction, arm, t, x, y, z, ab, tr, te, refit, check):
    p = slot(group, fraction, arm)
    fresh = refit and (check or not p.exists())
    if not fresh:
        pre = json.loads(gzip.decompress(p.read_bytes()))
    u, v = masked(x, z, arm)
    mix, report = m.search(u, ab, fit.pg.train if fresh else fit.replay(pre))
    report.update(
        inputs=s.stamp(ROOT / "inputs.json"),
        training=t.key.iloc[tr].tolist(),
        omitted=t.key.iloc[te].tolist(),
        group=group,
        fraction=fraction,
        block=arm,
    )
    s.save(p, report, check or not fresh)
    if not len(ab[0]) or any(row["status"] != "completed" for row in report["runs"]):
        raise ValueError(f"Search incomplete in {p.name}")
    result = {name: v @ weight for name, weight in mix.items()}
    result["Ridge"] = m.linear(u, y, v)
    if set(result) != set(SEARCH):
        raise ValueError("Missing search")
    weights = (
        pd.DataFrame.from_dict(mix, orient="index", columns=a.FEATURES)
        .rename_axis("rule")
        .reset_index()
    )
    return {label(arm, k): r for k, r in result.items()}, weights.assign(
        block=arm, fold=group, fraction=fraction
    )


def one(t, study, v, group, fraction, refit, check):
    tr, te = study.split(group, fraction)
    if set(t.family.iloc[tr]) & set(t.family.iloc[te]):
        raise ValueError("Training overlap")
    train = a.data(t.key.iloc[tr])
    y = train.joint.to_numpy(float)
    x, z = study.data(tr, y, te)
    ab = m.pairs(study.group[tr], study.family[tr], y)
    result = controls(t, study, v, tr, te, train, x, z)
    weights = []
    for arm in CUT:
        data, table = arm_fit(
            group, fraction, arm, t, x, y, z, ab, tr, te, refit, check
        )
        result.update(data)
        weights.append(table)
        print(group, fraction, arm, len(ab[0]), "complete", flush=True)
    result = pd.DataFrame(result)
    if not np.isfinite(result).all().all() or result.shape != (
        len(te),
        len(SUPPORT) + len(SEARCH) * len(CUT),
    ):
        raise ValueError("Invalid table")
    report = {
        "fraction": fraction,
        "fold": group,
        "training": len(tr),
        "families": t.family.iloc[tr].nunique(),
        "test": len(te),
        "inner_pairs": len(ab[0]),
    }
    return (
        result.assign(fold=group, key=t.key.iloc[te].tolist(), fraction=fraction),
        pd.concat(weights, ignore_index=True),
        report,
    )


def rules():
    return [*[label(arm, rule) for arm in CUT for rule in SEARCH], *SUPPORT]


def names(t):
    return (t.name + " (" + t.key + ")").set_axis(t.key)


def order(z, t):
    if z.duplicated(["fraction", "key"]).any() or len(z) != len(t) * len(ALPHA):
        raise ValueError("Incomplete coverage")
    ids = names(t)
    table = []
    for fraction in ALPHA:
        p = z[z.fraction.eq(fraction)].sort_values("key")
        if not np.array_equal(p.key, t.key) or not np.array_equal(p.fold, t.fold):
            raise ValueError("Wrong test set")
        for rule in rules():
            q = p.sort_values(["fold", rule, "key"], ascending=[True, False, True])
            top = q.groupby("fold").head(m.N)[["fraction", "fold", "key", rule]].copy()
            top["rank"] = top.groupby("fold").cumcount() + 1
            if len(top) != m.N * s.SPLITS or not top.key.is_unique:
                raise ValueError("Unequal budget")
            top["rule"] = rule
            top["id"] = top.key.map(ids)
            table.append(top.rename(columns={rule: "score"}))
    result = pd.concat(table, ignore_index=True)
    picks = {
        rule: v.id.tolist() for rule, v in result[result.fraction == 1].groupby("rule")
    }
    if set(picks) != set(rules()):
        raise ValueError("Incomplete ranking")
    return result, picks


def lock():
    h = [slot(g, f, arm) for g in range(s.SPLITS) for f in ALPHA for arm in CUT]
    if set(h) != set(FITS.glob("*.json.gz")):
        raise ValueError("Missing model")
    h.extend(
        [
            ROOT / n
            for n in [
                "inputs.json",
                "training.csv",
                "weights.csv",
                "scores.csv.gz",
                "choices.csv.gz",
            ]
        ]
    )
    h.extend([s.HERE / "amyloid_fit.py", ROUND / "round.json", ROUND / "picks.json"])
    return {str(f.relative_to(s.ROOT.parent)): s.stamp(f) for f in h}


def frozen():
    t = a.inputs()
    if json.loads((ROOT / "lock.json").read_text()) != lock():
        raise ValueError("Changed fits")
    z = s.table(ROOT / "scores.csv.gz")
    choices, picks = order(z, t)
    pd.testing.assert_frame_equal(s.table(ROOT / "choices.csv.gz"), choices)
    if json.loads((ROUND / "picks.json").read_text()) != picks:
        raise ValueError("Changed lists")
    return t, z, choices


def run(groups, refit, check):
    if (
        fit.pg.RELEASE != "0.19.0"
        or fit.pg.SEEDS != m.SEEDS
        or fit.pg.STEPS[-1] != 1200
    ):
        raise ValueError("Unexpected recipe")
    t = a.inputs()
    study, v = a.study(t)
    out = []
    for g in groups or range(s.SPLITS):
        for f in ALPHA:
            out.append(one(t, study, v, g, f, refit, check))
    if groups:
        return
    results, weights, train = zip(*out, strict=True)
    z = pd.concat(results, ignore_index=True)
    choices, picks = order(z, t)
    record = {
        "title": "Alzheimer’s · can tau and ATP guide an amyloid screen?",
        "design": "Retrospective comparison. Five slots in each of four held groups of drug families.",
        "endpoint": "At 2 µM, at least 20% lower Aβ42, no increase in Aβ42/Aβ40 and at least 90% cell survival. No clinical result.",
        "source": "research/treatment/current_v17/AMYLOID_PLAN.md",
    }
    for name, data in [
        (ROOT / "scores.csv.gz", z),
        (ROOT / "weights.csv", pd.concat(weights, ignore_index=True)),
        (ROOT / "training.csv", pd.DataFrame(train)),
        (ROOT / "choices.csv.gz", choices),
        (ROUND / "round.json", record),
        (ROUND / "picks.json", picks),
    ]:
        s.save(name, data, check)
    s.save(ROOT / "lock.json", lock(), check)
    frozen()
    print(len(z) * len(rules()), "scores", len(picks), "lists", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", type=int, nargs="+", choices=range(s.SPLITS))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.groups, args.refit, args.check)

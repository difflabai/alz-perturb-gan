"""Fill only missing similarities using training families. Freeze every pick before grading."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import context_rank as c
    import expanded_infer as e
    from expanded_infer import HERE, MODES, ROOT, D, P, before, emit, read, stamp
require_local(e, c, before, c.cd, c.cf)
PLAN = e.PLAN
CHOICES = P / "choices.csv.gz"
PRED = P / "estimates.csv.gz"
CHECK = P / "accuracy.csv"
LOCK = P / "lock.json"
ROUNDS = ROOT.parent / "rounds"
PANELS = {"all": "all compounds", "near": "compounds with measured RNA"}
FRACTIONS = (0.25, 0.5, 1.0)
MAIN = "Forward + hidden"
FORWARD = "Forward"
HIDDEN = "Hidden"
CHEM = "Chemistry"
NN = "Three neighbors"
EARLIER = "Earlier combination"
DMIX = "Forward + hidden · measured tissue"
PMIX = "Forward + hidden · compressed tissue"
LAND = "Forward + landmarks"
SHUFFLED = "Forward + shuffled"
CONTROLS = [FORWARD, HIDDEN, CHEM, NN, DMIX, PMIX, LAND, SHUFFLED]
GEN = "generated"
BASE = "second_generated"
LEVELS = [*e.LEVELS, "landmark", "shuffled"]
TISSUE = {"direct": DMIX, "projected": PMIX, "generated": MAIN}
COLUMNS = [f"{level}_{k}" for k in MODES for level in LEVELS]
K = 5


def path(panel):
    return ROUNDS / ("2026-12-21-expanded-" + panel)


def reference_means(y, train, query, groups):
    """The reference and fitted value may see exactly the same external families."""
    mean = np.empty((len(query), y.shape[1]))
    counts = np.empty(len(query), int)
    for family in np.unique(groups[query]):
        keep = train[groups[train] != family]
        if len(keep) < 2 or not np.isfinite(y[keep]).all():
            raise ValueError("Insufficient independent training drugs")
        rows = groups[query] == family
        mean[rows] = y[keep].mean(axis=0)
        counts[rows] = len(keep)
    return mean, counts


def regression(v, chem, rep, order, actual, strict):
    allow = np.ones(len(v), bool)
    if strict:
        ids = read(c.WIDE / "identity.csv")
        if not ids.key.equals(v.key) or ids.strict.dtype != bool:
            raise ValueError("Changed identities")
        allow = ids.strict.to_numpy()
    measured = v.key.isin(actual.index).to_numpy()
    train = allow & measured & c.fit.eligible(v)
    query = np.flatnonzero(v.test.to_numpy() & allow)
    family = v.family.to_numpy()
    keys = pd.Index(v.key.to_numpy()[query], name="key")
    y = actual[COLUMNS].reindex(v.key).to_numpy()
    if not np.array_equal(np.isfinite(y).all(axis=1), measured):
        raise ValueError("Missing RNA assigned")
    kernels = {k: (chem + c.roster.kernels.cosine(rep[k])) / 2 for k in MODES}
    for frac in FRACTIONS:
        chosen = c.fit.subset(v, train, frac, order)
        mean, n = reference_means(y, chosen, query, family)
        est = pd.DataFrame(index=keys)
        for k, kernel in kernels.items():
            cols = [j for j, name in enumerate(COLUMNS) if name.endswith("_" + k)]
            est[[COLUMNS[j] for j in cols]] = c.fit.ridge_blocks(
                kernel, chosen, query, family, y[:, cols]
            )
        alt = c.fit.ridge_blocks(
            chem, chosen, query, family, y[:, [COLUMNS.index(BASE)]]
        )
        if not np.isfinite(est).all().all() or not np.isfinite(alt).all():
            raise ValueError("Incomplete estimates")
        extra = pd.DataFrame(
            {
                "estimated_chemistry": alt[:, 0],
                "training_mean": mean[:, COLUMNS.index(BASE)],
                "training": len(chosen),
                "training_families": len(np.unique(family[chosen])),
                "available": n,
                "measured": measured[query],
                "fraction": frac,
                "strict": strict,
            },
            index=keys,
        )
        yield pd.concat([est, extra], axis=1)


def assess(t, actual):
    z = t[t.measured]
    y = actual.loc[z.index, BASE]
    records = []
    for method in [BASE, "estimated_chemistry", "training_mean"]:
        s = z[method]
        err = s - y
        records.append(
            {
                "strict": t.strict.iloc[0],
                "fraction": t.fraction.iloc[0],
                "rule": method,
                "n": len(z),
                "estimated": len(t) - len(z),
                "train": t.training.iloc[0],
                "families": t.training_families.iloc[0],
                "minimum": t.available.min(),
                "mae": err.abs().mean(),
                "rmse": np.sqrt(np.mean(err**2)),
                "bias": err.mean(),
                "pearson": s.corr(y) if s.nunique() > 1 else np.nan,
                "spearman": s.corr(y, method="spearman") if s.nunique() > 1 else np.nan,
            }
        )
    return records


def fill(measured, estimates):
    if (
        not measured.columns.is_unique
        or not measured.index.is_unique
        or not estimates.index.is_unique
    ):
        raise ValueError("Ambiguous profile")
    keep = estimates.measured
    if not keep.equals(
        pd.Series(estimates.index.isin(measured.index), index=estimates.index)
    ):
        raise ValueError("Pool drift")
    z = estimates.loc[:, COLUMNS].copy()
    z.loc[keep] = measured.loc[z.index[keep], COLUMNS]
    if not np.isfinite(z).all().all():
        raise ValueError("Incomplete predictions")
    return z


def combine(old, estimated, actual, near):
    complete = fill(actual, estimated)
    if near:
        complete = complete.loc[estimated.measured]
    keys = complete.index
    prior = old.pivot(index="key", columns="rule", values="score")
    if set(prior.index) != set(keys) or not np.isfinite(prior).all().all():
        raise ValueError("Mismatched forward method")
    prev = prior.loc[keys]
    z = (
        old[old.rule.eq(CHEM)]
        .set_index("key", drop=False, verify_integrity=True)
        .loc[keys]
        .copy()
    )
    z.index.name = None
    if not z.id.is_unique:
        raise ValueError("Duplicates")
    z["block"] = "lab"
    pair = before.pair
    f = prev[c.GEM[GEN]]
    h = complete[BASE]
    scores = {FORWARD: f, HIDDEN: h, CHEM: prev[CHEM], NN: prev[NN]}
    for k in MODES:
        scores[TISSUE[k]] = pair(prev[c.GEM[k]], complete["second_" + k])
    for title, feature in [
        ("Forward + first layer", "first"),
        ("Forward + output", "output"),
        (LAND, "landmark"),
        (SHUFFLED, "shuffled"),
    ]:
        scores[title] = pair(f, complete[feature + "_generated"])
    est = estimated.loc[keys]
    scores["Forward + opposite"] = pair(f, -h)
    scores["Opposite"] = -h
    scores["Estimates only"] = est[BASE]
    scores["Forward + estimates only"] = pair(f, est[BASE])
    scores["Chemistry estimates only"] = est.estimated_chemistry
    scores["Forward + chemistry estimates only"] = pair(f, est.estimated_chemistry)
    if near:
        scores[EARLIER] = prev[c.MAIN]
    else:
        q = h.where(est.measured, est.estimated_chemistry)
        scores["Forward + chemistry fill"] = pair(f, q)
        scores["Chemistry fill"] = q
    return z, scores


def rankings(v, chem, rep, order, actual, previous):
    forecasts = []
    picked = []
    quality = []
    for strict in (False, True):
        for t in regression(v, chem, rep, order, actual, strict):
            forecasts.append(t.reset_index())
            quality.extend(assess(t, actual))
            frac = t.fraction.iloc[0]
            for near in [False, True]:
                pool = (("strict", "strict near") if strict else (c.OPEN, c.NEAR))[
                    int(near)
                ]
                tag = ("strict " if strict else "") + ("near" if near else "all")
                old = previous[previous.pool.eq(pool) & previous.fraction.eq(frac)]
                z, scores = combine(old, t, actual, near)
                if not strict and len(z) != c.COUNTS[D][int(near)]:
                    raise ValueError("Unpaired comparison")
                u = before.selected(z, scores, tag, K, frac)
                u["measured"] = u.key.isin(actual.index)
                picked.append(
                    u[
                        [
                            "key",
                            "panel",
                            "fraction",
                            "method",
                            "score",
                            "rank",
                            "chosen",
                            "tied",
                            "measured",
                        ]
                    ]
                )
    return (
        pd.concat(forecasts, ignore_index=True),
        pd.DataFrame(quality),
        pd.concat(picked, ignore_index=True),
    )


def attach(t):
    wide = (
        read(c.WIDE / "compounds.csv").query("test")[["key", "name", "family"]].copy()
    )
    wide["id"] = wide.name + " (" + wide.key + ")"
    wide["block"] = "lab"
    z = t.merge(wide, on="key", how="left", validate="m:1")
    if z.id.isna().any() or not z.chosen.eq(z["rank"] <= K).all():
        raise ValueError("Changed rankings")
    return z


def receipt():
    files = [
        HERE / "EXPANDED_PLAN.md",
        HERE / "expanded_rank.py",
        e.INFO,
        e.DATA,
        c.OUT / "lock.json",
        c.WIDE / "identity.csv",
        c.WIDE / "compounds.csv",
        CHOICES,
        PRED,
        CHECK,
    ]
    for panel in PANELS:
        files.extend([path(panel) / name for name in ("round.json", "picks.json")])
    return {
        "plan": PLAN,
        "files": {str(file.relative_to(ROOT.parent)): stamp(file) for file in files},
    }


def frozen():
    e.frozen()
    if json.loads(LOCK.read_bytes()) != receipt():
        raise ValueError("Changed predictions")
    z = attach(read(CHOICES))
    if z.duplicated(["panel", "fraction", "method", "key"]).any():
        raise ValueError("Repeated order")
    for panel in PANELS:
        if before.picks(z, panel) != json.loads(
            (path(panel) / "picks.json").read_bytes()
        ):
            raise ValueError("Changed choices")
    return z


def run(check):
    c.inputs.check_sources()
    previous = c.frozen()
    actual = e.frozen()
    v, chem, order = c.inputs.study()
    if set(actual.index) - set(v.key):
        raise ValueError("Unmatched drug measurement")
    t, bits = c.cf.frozen()
    rep = c.drug_vectors(t, bits, v)
    estimates, accuracy, orders = rankings(v, chem, rep, order, actual, previous)
    z = attach(orders)
    for file, table in ((PRED, estimates), (CHECK, accuracy), (CHOICES, orders)):
        emit(file, table, check)
    for panel, title in PANELS.items():
        spec = {
            "title": c.META + " · extending the search · " + title,
            "endpoint": before.LAB[D],
            "source": "research/treatment/current_v17/EXPANDED_PLAN.md",
            "design": "Retrospective. Hold out whole chemical families. Compare five picks on exactly the same drugs.",
        }
        emit(path(panel) / "round.json", spec, check)
        emit(path(panel) / "picks.json", before.picks(z, panel), check)
    emit(LOCK, receipt(), check)
    print("Saved", D, len(frozen()), "ranks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

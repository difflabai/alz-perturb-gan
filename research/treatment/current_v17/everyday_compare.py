"""Test frozen selections at equal budgets. Bound missed results jointly and keep tied alternatives."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import everyday_rank as er
from context_data import publish
from everyday_screen import OUT, D, read, save, stamp

SEED = 20261224
N_BOOT = 5000
DB = {
    "drug_molecule": "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c",
    "drug_mechanism_of_action": "8484accd3383837e0eaac2164eed89991daf58dc93f0a599072fb7e5ef4f6c28",
}


def linkages(check):
    """Include individual members of protein complexes in sensitivity analyses only."""

    def get(k, cols):
        path = Path(os.environ["TARGETS"]) / k / "00000000.parquet"
        if stamp(path) != DB[k]:
            raise ValueError("Input changed")
        return pd.read_parquet(path, columns=cols, use_threads=False)

    t = read(OUT / "targets.csv")
    x = get("drug_molecule", ["id", "parentId"])
    lookup = x.parentId.fillna(x.id)
    lookup.index = x.id
    m = get("drug_mechanism_of_action", ["targets", "chemblIds"])
    a = m.explode("chemblIds").explode("targets")
    a["parent"] = a.chemblIds.map(lookup)
    q = (
        a.loc[
            a.parent.isin(t.loc[t.mapped | t.molecule, "parent"]), ["parent", "targets"]
        ]
        .dropna()
        .rename(columns={"targets": "target"})
    )
    q = q.drop_duplicates().sort_values(["parent", "target"], ignore_index=True)
    if not q.target.str.fullmatch("ENSG[0-9]+").all():
        raise ValueError("Check target identifiers")
    verified = read(OUT / "links.csv")[["parent", "target"]].drop_duplicates()
    if len(q.merge(verified)) != len(verified):
        raise ValueError("Missing primary link")
    save("dependence.csv", q, check)


def families(records):
    labels = list(range(len(records)))
    seen = {}
    for i, v in enumerate(records):
        for target in sorted(v):
            if target in seen:
                old = labels[i]
                new = labels[seen[target]]
                labels = [new if x == old else x for x in labels]
            seen[target] = i
    return np.unique(labels, return_inverse=True)[1]


def budget(score, k):
    """Equal allocation at the cutoff. Input is ordered by score and frozen tie-break."""
    n = len(score)
    if not 0 < k <= n or not np.isfinite(score).all() or np.any(np.diff(score) > 0):
        raise ValueError("Check ranking")
    threshold = score[k - 1]
    w = np.zeros(n)
    w[score > threshold] = 1
    tied = score == threshold
    w[tied] = (k - w.sum()) / tied.sum()
    return w


def precision(score, y):
    """Threshold-average precision among resolved rows. Include all ties at each cut."""
    if not len(y) or y.sum() == 0:
        return np.nan
    if (np.diff(score) > 0).any():
        raise ValueError("Wrong order")
    ends = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]
    hits = np.cumsum(y)[ends]
    return float(np.dot(np.diff(np.r_[0, hits]), hits / (ends + 1)) / y.sum())


def bounds(delta, hits, unknown):
    known = delta @ hits
    missing = delta[unknown]
    return known + np.minimum(missing, 0).sum(), known + np.maximum(missing, 0).sum()


def draws(u, n=N_BOOT):
    groups = np.unique(u)
    if not np.array_equal(groups, np.arange(len(groups))):
        raise ValueError("Sparse group indices")
    return np.random.default_rng(SEED).multinomial(
        len(groups), [1 / len(groups)] * len(groups), size=n
    )[:, u]


def versions(t):
    yield "all", t
    yield "two_arms", t[t.arms == 2]
    yield "new_trials", t[~t.previous]
    yield "measured", t[t.covered]
    yield (
        "registry_only",
        t.assign(outcome=t.outcome.where(t.test_source == "registry", "unknown")),
    )
    yield (
        "larger",
        t.assign(
            outcome=t.outcome.mask(
                (t.outcome == "pass") & (t.larger == "no"), "fail"
            ).mask((t.outcome == "pass") & (t.larger == "unknown"), "unknown")
        ),
    )
    if D == "copd":
        yield (
            "without_later_NOTUS",
            t.assign(outcome=t.outcome.mask(t.trial.eq("NCT04456673"), "unknown")),
        )
    if D == "osteo":
        yield (
            "ECKO_first_fracture",
            t.assign(outcome=t.outcome.mask(t.trial.eq("NCT00150969"), "pass")),
        )
    sets = {}
    for k, values in zip(t.parent, t.targets, strict=True):
        for g in values:
            sets.setdefault(g, []).append(k)
    for g, keys in sorted(sets.items()):
        yield "without_" + g, t[~t.parent.isin(keys)]


def rescore(where, roster, methods, ranks):
    panel = methods.panel.iloc[0]
    primary = er.MAIN[panel]
    k = er.BUDGET
    if set(methods.k) != {k} or methods[methods.primary].method.to_list() != [primary]:
        raise ValueError("Changed design")
    rival = methods.set_index("method").baseline
    order = methods.method.to_list()
    row = order.index(primary)
    simple = rival.loc[order].to_numpy(bool)
    t = roster.set_index("parent", verify_integrity=True).sort_index()
    n = len(t)
    y = t.outcome.eq("pass").to_numpy(int)
    u = t.outcome.eq("unknown").to_numpy(bool)
    fam = families(t.targets)
    info = {
        "panel": panel,
        "subset": where,
        "drugs": n,
        "families": len(np.unique(fam)),
        "positive": y.sum(),
        "unknown": u.sum(),
        "k": k,
    }
    if n < k:
        return [{**info, "available": False}], [], {**info, "available": False}
    stats = []
    chosen = np.zeros((len(order), n), int)
    weighted = np.zeros_like(chosen, dtype=float)
    for j, key in enumerate(order):
        r = ranks[(ranks.method == key) & ranks.parent.isin(t.index)].sort_values(
            "rank"
        )
        ids = t.index.get_indexer(r.parent)
        if not np.array_equal(np.sort(ids), np.arange(n)):
            raise ValueError("Roster mismatch")
        if not np.array_equal(t.trial.iloc[ids], r.trial):
            raise ValueError("Wrong trial")
        score = r.score.to_numpy(float)
        chosen[j, ids[:k]] = 1
        weighted[j, ids] = budget(score, k)
        known = ids[~u[ids]]
        ap = precision(score[~u[ids]], y[known])
        count = chosen[j] @ y
        unresolved = chosen[j] @ u
        stats.append(
            {
                **info,
                "available": True,
                "method": key,
                "primary": j == row,
                "baseline": simple[j],
                "picks": "|".join(t.drug.iloc[ids[:k]]),
                "hits": count,
                "unresolved": unresolved,
                "miss": k - count - unresolved,
                "larger_hits": chosen[j] @ (y * t.larger.eq("yes").to_numpy(int)),
                "expected_tied": weighted[j] @ y,
                "unresolved_tied": weighted[j] @ u,
                "ap": ap,
                "random_min": k * y.sum() / n,
                "random_max": k * (y.sum() + u.sum()) / n,
                "upper_tail": hypergeom.sf(count - 1, n, y.sum(), k),
            }
        )
    table = pd.DataFrame(stats)
    maximum = table.hits[simple].max()
    best = table[simple & (table.hits == maximum)]
    res = table.iloc[row]
    expanded = where in {
        "all",
        "two_arms",
        "new_trials",
        "measured",
        "registry_only",
        "larger",
        "ECKO_first_fracture",
    }
    paired = draws(fam) @ (chosen * y).T if expanded else None
    details = []
    for j, key in enumerate(order):
        if j == row:
            continue
        delta = chosen[row] - chosen[j]
        lo, hi = bounds(delta, y, u)
        low, high = bounds(weighted[row] - weighted[j], y, u)
        bottom, top = (
            np.percentile(paired[:, row] - paired[:, j], [2.5, 97.5])
            if expanded
            else (np.nan, np.nan)
        )
        details.append(
            {
                "panel": panel,
                "subset": where,
                "method": primary,
                "against": key,
                "baseline": simple[j],
                "overlap": chosen[row] @ chosen[j],
                "observed": delta @ y,
                "minimum": lo,
                "maximum": hi,
                "with_ties": (weighted[row] - weighted[j]) @ y,
                "tied_min": low,
                "tied_max": high,
                "boot_low": bottom,
                "boot_high": top,
            }
        )
    if expanded:
        bootstrap = paired[:, row] - paired[:, simple].max(axis=1)
        low, high = np.percentile(bootstrap, [2.5, 97.5])
    else:
        low = high = np.nan
    limits = pd.DataFrame(details)
    worst = limits[limits.baseline]
    measured = limits[limits.against.isin(["direct", "gene_direct"])]
    if len(measured) != (1 if panel == "target" else 2):
        raise ValueError("No direct control")
    main = {
        **info,
        "available": True,
        "method": primary,
        "hits": res.hits,
        "unresolved": res.unresolved,
        "upper_tail": res.upper_tail,
        "strongest": "|".join(best.method),
        "best_hits": maximum,
        "gain": res.hits - maximum,
        "against_all_min": worst.minimum.min(),
        "tied_min": worst.tied_min.min(),
        "direct_lower": measured.minimum.min(),
        "boot_low": low,
        "boot_high": high,
    }
    return stats, details, main


def run(check, links=False):
    if links:
        linkages(check)
    links = read(OUT / "dependence.csv")
    sets = links.groupby("parent").target.agg(set).to_dict()
    targets = read(OUT / "targets.csv")
    scores = read(OUT / "results.csv")
    selected = scores[scores.selected]
    if scores.trial.duplicated().any() or not selected.trial.reset_index(
        drop=True
    ).equals(targets.trial):
        raise ValueError("Study changed")
    if not set(scores.outcome) <= {"pass", "fail", "unknown"}:
        raise ValueError("Unexpected outcome")
    t = selected.merge(
        targets[["parent", "trial", "covered", "mapped", "molecule"]],
        on=["trial", "parent"],
        validate="1:1",
    )
    t["targets"] = [sets.get(x, set()) for x in t.parent]
    methods = read(OUT / "methods.csv")
    ranks = er.frozen()
    results, comparisons, summary = [], [], []
    for panel, column in [("target", "mapped"), ("structure", "molecule")]:
        group = methods[methods.panel == panel]
        medicines = t[t[column]]
        rank = ranks[ranks.panel == panel]
        path = er.manifest(panel)
        picks = json.loads((path / "picks.json").read_text())
        if set(rank.parent) != set(medicines.parent):
            raise ValueError("Missing data")
        for m in group.itertuples():
            q = rank[rank.method == m.method]
            if picks[m.name] != q[
                q.picked
            ].parent.to_list() or q.trial.nunique() != len(q):
                raise ValueError("Missing choice")
        published = (
            medicines[["parent", "outcome"]]
            .sort_values("parent")
            .rename(columns={"parent": "id"})
        )
        publish(path / "outcomes.csv", published, check)
        for where, subset in versions(medicines):
            a, b, c = rescore(where, subset, group, rank)
            results.extend(a)
            comparisons.extend(b)
            summary.append(c)
    main = pd.DataFrame(summary)
    for panel in er.ROUNDS:
        t = main[main.panel == panel]
        full = t[t.subset.eq("all")].iloc[0]
        omissions = t[
            t.subset.str.startswith("without_ENSG")
            | t.subset.isin(["new_trials", "measured"])
        ]
        robust = bool(
            len(omissions)
            and omissions.available.all()
            and (omissions.direct_lower > 0).all()
            and (omissions.against_all_min > 0).all()
        )
        main.loc[t.index, "follow_up"] = bool(
            full.gain >= 2 and full.upper_tail <= 0.05 and full.boot_low > 0 and robust
        )
        print(
            D,
            panel,
            "hits",
            full.hits,
            "unknown",
            full.unresolved,
            "best",
            full.best_hits,
            "bootstrap",
            full.boot_low,
            full.boot_high,
            "omissions",
            len(omissions),
            robust,
            flush=True,
        )
    save("comparison.csv", pd.DataFrame(results), check)
    save("paired.csv", pd.DataFrame(comparisons), check)
    save("decision.csv", main, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--links", action="store_true")
    a = p.parse_args()
    run(a.check, a.links)

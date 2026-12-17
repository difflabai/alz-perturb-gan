"""Family-blocked prediction and fixed percentile combinations for the wider panels."""

import argparse

import numpy as np
import pandas as pd
from scipy.linalg import solve

from inputs import CG, COMPS, MAIN, OBS, POOLS, PRIME, RNA, RULES, check_sources, study
from roster import HERE, ROOT, ROUND, D, emit, kernels, read
from vectors import features

TITLE = {
    "copd": "Airway growth in two donors at 5 µM",
    "osteo": "Low formation in a separate study",
    "alz": "Repeat tau change with preserved ATP at 5 µM",
}[D]
ENDPOINT = {
    "copd": "Growth Z above 1.96 in each of two donors.",
    "osteo": "ALP per DNA at day 14 at most 70% of control including reading error. A hit is a warning.",
    "alz": "Tau ratio Z below −2 and ATP Z at least −1 on both readings.",
}[D]
LONG = ["Disease reversal", "ParticleGAN reversal"]
FRACS = (0.25, 0.5, 1.0)


def training(v):
    # Preserve the row and full parent key. Only take the training columns.
    if D == "copd":
        a = read("cell_checks/donors.csv").set_index("entry")
        y = a.loc[v.code, ["donor1", "donor2a"]].to_numpy(float)
    elif D == "alz":
        f = ROOT.parents[1] / "paper_watch/drug_screen/results/held_out_predictions.csv"
        a = (
            read(f, usecols=["parent", "cas", "worst_tau", "worst_viability"])
            .set_index("parent")
            .loc[v.smiles]
        )
        if a.cas.tolist() != v.code.tolist():
            raise ValueError("Ambiguous tau row")
        y = a[["worst_tau", "worst_viability"]].to_numpy(float)
    else:
        a = read("morphology/training.csv")
        b = read("morphology/parents.csv").query("series=='signaling'")
        t = a.merge(b[["key", "number", "name"]], on=["number", "name"], validate="1:1")
        if len(t) != 73:
            raise ValueError("Incomplete training values")
        y = v.key.map(t.groupby("key").alp.mean()).to_numpy(float)[:, None]
        if np.isfinite(y[v.test]).any():
            raise ValueError("Formation test exposure")
    if not np.isfinite(y[eligible(v)]).all():
        raise ValueError("Missing training readings")
    return y


def eligible(v):
    return ~v.test.to_numpy() if D == "osteo" else np.ones(len(v), bool)


def margin(p, study=D):
    if study == "copd":
        return np.min(p, axis=1)
    if study == "alz":
        return np.minimum(-p[:, 0] - 2, p[:, 1] + 1)
    if study == "osteo":
        return -p[:, 0]
    raise ValueError(study)


def ridge_blocks(k, train, query, group, y):
    """Unit penalty plus intercept, holding out a whole family in one solve.

    For a training block H the prediction weights on its complement are
    -inv(P[H,H]) @ P[H,~H] with P the intercept-adjusted inverse of K+I.
    No held observation enters the product. See test_wider for brute refits.
    """
    sub = k[np.ix_(train, train)].copy()
    sub.flat[:: len(train) + 1] += 1
    a = solve(sub, np.eye(len(train)), assume_a="pos", check_finite=False)
    h = a.sum(0)
    p = a - np.outer(h, h) / h.sum()
    ans = np.empty((len(query), y.shape[1]))
    src = group[train]
    dst = group[query]
    # Targets lacking a training relative can all be evaluated in one product.
    simple = ~np.isin(dst, src)
    if simple.any():
        cross = k[np.ix_(query[simple], train)]
        ans[simple] = cross @ (p @ y[train]) + (h @ y[train]) / h.sum()
    for fam in np.unique(dst[~simple]):
        q = dst == fam
        inside = src == fam
        outside = ~inside
        if outside.sum() < 2:
            raise ValueError("Insufficient independent drugs")
        hold = train[inside]
        remain = train[outside]
        if np.isin(query[q], hold).all():
            hi = np.flatnonzero(inside)
            at = pd.Index(hold).get_indexer(query[q])
            b = -(p[np.ix_(hi, outside)] @ y[remain])
            ans[q] = solve(p[np.ix_(hi, hi)], b, assume_a="pos", check_finite=False)[at]
        else:
            # Different training and testing molecules, but from the same family.
            ans[q] = (
                kernels.ridge(k[np.ix_(remain, remain)], k[np.ix_(query[q], remain)])
                @ y[remain]
            )
    return ans


def blocks(chem, train, query, group, y):
    ans = np.empty((2, len(query), y.shape[1]))
    for fam in np.unique(group[query]):
        q = group[query] == fam
        keep = train[group[train] != fam]
        if len(keep) < 3:
            raise ValueError("Missing neighbors")
        ans[0, q] = y[keep].mean(0)
        ans[1, q] = kernels.neighbors(chem[np.ix_(query[q], keep)]) @ y[keep]
    return ans


def subset(v, eligible, frac, order):
    fam = v.family.to_numpy()
    allowed = order[np.isin(order, fam[eligible])]
    n = max(1, int(np.ceil(frac * len(allowed))))
    return np.flatnonzero(eligible & np.isin(fam, allowed[:n]))


def predict(v, y, chem, mat, fit, test, order, simple=True):
    g = v.family.to_numpy()
    idx = pd.Index(v.key.to_numpy()[test])
    out = {}
    audit = []
    for fraction in FRACS:
        tr = subset(v, fit, fraction, order)
        if len(set(g[tr])) < 3:
            continue
        a = {}
        if simple:
            m, h = blocks(chem, tr, test, g, y)
            a[RULES[0]] = margin(m)
            a[RULES[1]] = margin(h)
        for name, k in mat.items():
            a[name] = margin(ridge_blocks(k, tr, test, g, y))
        if not np.isfinite(pd.DataFrame(a).to_numpy()).all():
            raise ValueError("Missing predictions")
        out[fraction] = pd.DataFrame(a, index=idx).round(12)
        counts = pd.Series(g[tr]).value_counts()
        audit.append(
            {
                "fraction": fraction,
                "training": len(tr),
                "families": len(counts),
                "held": len(test),
                "minimum_fit": len(tr)
                - int(counts.reindex(g[test], fill_value=0).max()),
            }
        )
    return out, audit


def ranked(v, score, pool, fraction):
    if score.index.has_duplicates or not np.isfinite(score.to_numpy()).all():
        raise ValueError(pool)
    t = v.set_index("key").loc[score.index, ["name", "family", "previous"]].copy()
    t.index.name = "key"
    s = pd.concat([t, score], axis=1).rename_axis("key").reset_index()
    z = s.melt(
        id_vars=["key", "name", "family", "previous"],
        var_name="rule",
        value_name="score",
    )
    z = z.sort_values(["rule", "score", "key"], ascending=[True, False, True])
    z["rank"] = z.groupby("rule").cumcount() + 1
    if not z.groupby("rule").size().eq(len(score)).all():
        raise ValueError("Coverage drift")
    z["id"] = z.name + " (" + z.key + ")"
    return z.assign(pool=pool, fraction=fraction)


def combine(t):
    s = t.copy()
    r = t.rank(method="average", pct=True)
    for name, other in [(PRIME, CG), (OBS, "CellGemma measured")]:
        s[name] = (0.5 * (r[MAIN] + r[other])).round(13)
    return s


def routine(v, y, chem, order, strict=False):
    results = []
    audit = []
    ok = (
        read(HERE / "identity.csv").strict.to_numpy()
        if strict
        else np.ones(len(v), bool)
    )
    fit = ok & eligible(v)
    test = ok & v.test.to_numpy()
    idx = np.flatnonzero(test)
    data = features()
    matrix = {"Chemistry": chem}
    for name, a in data.items():
        matrix["CellGemma " + name] = (chem + kernels.cosine(a)) / 2
    base, summary = predict(v, y, chem, matrix, fit, idx, order)
    family = "strict" if strict else "no RNA required"
    audit += [dict(pool=family, **r) for r in summary]
    for f, b in base.items():
        results.append(ranked(v, b, family, f))
    signal = read(HERE / "signals.csv")
    all_vectors = read(HERE / "vectors.csv.gz")
    for pool in ["near"] if strict else POOLS:
        a = signal[signal.pool == pool].drop(columns="pool").set_index("key")
        mask = v.key.isin(a.index).to_numpy()
        q = np.flatnonzero(mask & test)
        if len(q) < 10:
            continue
        key = v.key.to_numpy()[q]
        x = all_vectors[all_vectors.pool == pool].drop(columns="pool").set_index("key")
        z = x.reindex(v.key, fill_value=0.0).to_numpy()
        if not np.array_equal((np.linalg.norm(z, axis=1) > 0), mask):
            raise ValueError("Missing vectors")
        rna = kernels.cosine(z)
        aux = {}
        pack = "strict near" if strict else pool
        if len(set(v.family[fit & mask])) >= 4:
            aux, summ = predict(
                v,
                y,
                chem,
                {RNA[0]: rna, RNA[1]: (chem + rna) / 2},
                fit & mask,
                q,
                order,
                False,
            )
            audit += [dict(pool=pack, **r) for r in summ]
        for frac, b in base.items():
            parts = [b.loc[key], a.loc[key]]
            if frac in aux:
                parts.append(aux[frac])
            t = combine(pd.concat(parts, axis=1))
            results.append(ranked(v, t, pack, frac))
        if pool == "all" and not strict:
            # Same primary drugs but restore distant cell lines as a sensitivity.
            common = signal[signal.pool == "near"].key
            pick = np.flatnonzero(test & v.key.isin(common))
            kk = v.key.to_numpy()[pick]
            r, info = predict(
                v,
                y,
                chem,
                {RNA[0]: rna, RNA[1]: (chem + rna) / 2},
                fit & v.key.isin(common).to_numpy(),
                pick,
                order,
                False,
            )
            audit += [dict(pool="same drugs", **j) for j in info]
            parts = [base[1.0].loc[kk], a.loc[kk], r[1.0]]
            results.append(
                ranked(v, combine(pd.concat(parts, axis=1)), "same drugs", 1.0)
            )
    return pd.concat(results, ignore_index=True), audit


def freeze(check=False):
    check_sources()
    v, chem, order = study()
    y = training(v)
    tables = []
    counts = []
    for strict in (False, True):
        t, rows = routine(v, y, chem, order, strict)
        tables.append(t)
        counts += rows
    z = pd.concat(tables, ignore_index=True)
    s = z[(z.pool == "near") & (z.fraction == 1)]
    picks = {name: a.id.head(5).tolist() for name, a in s.groupby("rule")}
    if not all(k in picks for k in [*COMPS, PRIME, MAIN]):
        raise ValueError("Missing rule")
    n = s.key.nunique()
    emit("training.csv", pd.DataFrame(counts), check)
    emit("predictions.csv.gz", z, check)
    emit("lists.csv", s[s["rank"] <= 10], check)
    emit(ROUND / "picks.json", picks, check)
    emit(
        ROUND / "round.json",
        {
            "title": TITLE,
            "endpoint": ENDPOINT,
            "design": f"Retrospective. Five slots per method for the same {n} compounds. Whole chemical families withheld. All drug RNA profiles within a factor of two of the reference level. Historical outcomes.",
            "source": "research/treatment/wider_tests/PLAN.md",
        },
        check,
    )
    print(D, n, len(picks), "methods", len(z), "records")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    freeze(**vars(p.parse_args()))

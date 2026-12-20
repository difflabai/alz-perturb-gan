"""Compare each same-plate drug pair by whether the predicted difference points the right way."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import gene_first as first
import gene_generate as generate
import gene_inputs as g

BASE = "generated"
REF = ["reference", "direct", "projected", "vehicle"]
CONTROL = "First well"
SEED = 20122026
BUCKETS = 4


def assay(counts, dictionary):
    # The older loader intersects an additional, case-sensitive reference.
    # Keep the full, already locked upper-case symbol axis instead.
    tl = g.tl
    tl.archive.check_inputs()
    if (
        tl.archive.digest(counts) != tl.archive.RAW
        or g.stamp(dictionary)
        != "806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed"
    ):
        raise ValueError("Unregistered input")
    reads = pd.read_csv(
        counts,
        sep="\t",
        dtype={"sample_name": "category", "gene_id": "category", "count": "int64"},
    )
    reads["gene_id"] = reads.gene_id.cat.rename_categories(
        lambda v: v.partition(".")[0]
    )
    if (
        len(reads) != 8879947
        or reads.isna().any().any()
        or reads["count"].min() < 1
        or reads.duplicated(["sample_name", "gene_id"]).any()
    ):
        raise ValueError("Count matrix changed")
    totals = reads.groupby("sample_name", observed=True)["count"].sum().sort_index()
    totals.index = totals.index.astype(object)
    meta = pd.read_csv(tl.LAB / "plates.csv", float_precision="round_trip")
    coverage = tl.archive.select(totals, meta)
    tl.archive.save("coverage.csv", coverage, True)
    t = coverage[coverage.reason.eq("retained")].set_index(
        "well", verify_integrity=True
    )
    allowed = reads[reads.sample_name.isin(meta.well)]
    raw = (
        allowed.pivot(index="sample_name", columns="gene_id", values="count")
        .fillna(0)
        .loc[t.index]
    )
    stored = pd.read_csv(tl.LAB / "counts.csv.gz", index_col=0)
    pd.testing.assert_index_equal(t.index, stored.index)
    np.testing.assert_array_equal(raw[stored.columns], stored)
    np.testing.assert_array_equal(raw.sum(1), t.total)
    z = g.read(g.OUT / "genes.csv.gz")
    if (
        not z.ensembl_id.is_unique
        or z.ensembl_id.isna().any()
        or not z.ensembl_id.isin(reads.gene_id.cat.categories).all()
    ):
        raise ValueError("Missing symbols")
    # A gene present in the parent archive can have zero counts in every retained well.
    absent = z.ensembl_id[~z.ensembl_id.isin(raw.columns)]
    if allowed.gene_id.isin(absent).any():
        raise ValueError("Dropped nonzero counts")
    print(len(absent), "sparse columns with no counts on these plates", len(z), "genes")
    raw = raw.reindex(columns=z.ensembl_id, fill_value=0)
    raw = np.log2(1 + raw[z.ensembl_id].div(t.total, axis=0) * 1e6)
    t = t.sort_index()
    v = g.read(g.OUT / "compounds.csv")
    observed = []
    for level in g.LEVELS:
        for drug in v.itertuples():
            plate = t[t.plate.eq(drug.plate)]
            ids = plate[plate.id.eq(drug.id) & plate.level_uM.eq(level)].index
            u = plate[plate.drug.eq("dmso")].index
            if (
                len(ids) < 3
                or len(ids) != (drug.low_n if level == 1 else drug.high_n)
                or len(u) < 6
            ):
                raise ValueError(("Missing wells", drug.id, level, len(ids), len(u)))
            x = raw.loc[ids].to_numpy()
            ref = raw.loc[u].mean().to_numpy()
            observed.append((x.mean(0) - ref, x[0] - ref, x[1:].mean(0) - ref))
    a, b, c = np.stack(observed).transpose(1, 0, 2)
    if not np.isfinite([a, b, c]).all():
        raise ValueError("Invalid observations")
    return a, b, c


def choices():
    drugs = g.read(g.OUT / "compounds.csv")
    return pd.concat([drugs.assign(um=k) for k in g.LEVELS], ignore_index=True)


def select(t, state, v, query):
    if len(t) != len(v):
        raise ValueError("Inconsistent data")
    t = t.reset_index(drop=True)
    a = t[t.key.ne("blank") & t.state.eq(state)].copy()
    a["at"] = a.index
    ids = query.merge(
        a[["key", "um", "plate", "at"]],
        on=["key", "um", "plate"],
        how="left",
        validate="1:1",
    )
    if ids["at"].isna().any():
        raise ValueError("Missing query")
    return v[ids["at"].to_numpy(int)].astype(float)


def models(query, one=True):
    t = g.read(g.OUT / "inputs.csv")
    preds = first.frozen()
    for state in g.STATES:
        yield (
            "expected",
            state,
            select(t[t.state.eq(state)], state, preds[state], query),
        )
    if not one:
        return
    meta, w = generate.frozen()
    for k in g.SAMPLED:
        for cap in (320, generate.CAP):
            pool = []
            for seed in generate.SEEDS:
                x = meta[meta.state.eq(k) & meta.limit.eq(cap) & meta.seed.eq(seed)]
                y = select(x, k, w[x.index], query)
                pool.append(y)
                yield f"{cap}_{seed}", k, y
            yield str(cap), k, np.mean(pool, axis=0)


def pairs(t):
    i, j = np.triu_indices(len(t), 1)

    def item(k):
        return t[k].to_numpy()

    m = (
        (item("um")[i] == item("um")[j])
        & (item("plate")[i] == item("plate")[j])
        & (item("family")[i] != item("family")[j])
    )
    i, j = i[m], j[m]
    a, b = item("um")[i], item("plate")[i]
    groups = pd.factorize(pd.MultiIndex.from_arrays([a, b]), sort=True)[0]
    if len(np.unique(groups)) != BUCKETS:
        raise ValueError("Wrong number of groups")
    return i, j, groups


def credits(i, j, pred, truth):
    # A common baseline cancels analytically. Move it near zero before the matrix product.
    if (
        pred.shape != truth.shape
        or not np.isfinite(pred).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError("Invalid or missing predictions")
    c = (pred - pred.mean(0)) @ (truth - truth.mean(0)).T
    direct = c[i, i] + c[j, j]
    crossed = c[i, j] + c[j, i]
    delta = direct - crossed
    # Recompute close calls from direct differences to prevent arbitrary outcomes on ties.
    uncertain = np.flatnonzero(
        abs(delta) <= 1e-11 * np.maximum(1.0, np.maximum(abs(direct), abs(crossed)))
    )
    for ix in uncertain:
        a, b = i[ix], j[ix]
        delta[ix] = np.dot(pred[a] - pred[b], truth[a] - truth[b])
    return (1 + np.sign(delta)) / 2


def means(y, group):
    return np.stack([y[group == i].mean(0) for i in range(BUCKETS)])


def bootstrap(t, i, j, group, y, draws=10000):
    f, labels = pd.factorize(t.family, sort=True)
    n = len(labels)
    if n != 52:
        raise ValueError("Changed family count")
    gen = np.random.default_rng(SEED)
    w = gen.multinomial(n, np.full(n, 1 / n), size=draws)
    result = []
    for k in range(BUCKETS):
        selected = group == k
        left = f[i[selected]]
        right = f[j[selected]]
        a = np.zeros((n, n, y.shape[1] + 1))
        v = np.column_stack([np.ones(selected.sum()), y[selected]])
        np.add.at(a, (left, right), v)
        m = (w[:, :, None] * w[:, None, :]).reshape(len(w), -1) @ a.reshape(n * n, -1)
        ok = m[:, 0] > 0
        m[~ok] = np.nan
        result.append(m[:, 1:] / m[:, :1])
    z = np.mean(result, axis=0)
    return z[np.isfinite(z).all(1)]


def swap_test(z, obs, rng):
    # Counterfactual: shuffle the drugs within each plate, paired across doses.
    k = len(z) // 2
    ids = np.arange(k)
    for p in g.PLATES:
        pos = np.flatnonzero(z.plate.to_numpy()[:k] == p)
        ids[pos] = rng.permutation(pos)
    return obs[np.r_[ids, ids + k]]


def evaluate(t, measures, predictions):
    y, first_well, others = measures
    k = len(t) // 2
    if (
        not t.key.iloc[:k]
        .reset_index(drop=True)
        .equals(t.key.iloc[k:].reset_index(drop=True))
    ):
        raise ValueError("Drug order changed")
    i, j, group = pairs(t)
    low = np.arange(k)
    records = []
    scores = []
    for how, state, prediction in [*predictions, ("measured", CONTROL, first_well)]:
        truth = others if state == CONTROL else y
        v = credits(i, j, prediction, truth)
        dose = credits(low, low + k, prediction, truth)
        a = means(v, group)
        rc = {
            "output": how,
            "state": state,
            "n_pairs": len(v),
            "tied": int((v == 0.5).sum()),
            "score": a.mean(),
            "amount": dose.mean(),
            "ties_amount": int((dose == 0.5).sum()),
        }
        for m in range(BUCKETS):
            q = np.flatnonzero(group == m)
            r = t.iloc[i[q[0]]]
            label = f"{r.plate}_{r.um}"
            rc[label] = a[m]
            rc["pairs_" + label] = len(q)
        records.append(rc)
        scores.append(v)
    a = np.column_stack(scores)
    est = pd.DataFrame(records)
    d = bootstrap(t, i, j, group, a)
    if len(d) < 9990:
        raise ValueError("Insufficient draws")
    est["draws"] = len(d)
    est["low"], est["high"] = np.quantile(d, [0.025, 0.975], axis=0)
    dif = []
    for how in ["expected", "320", str(generate.CAP)]:
        ix = est[est.output.eq(how)]
        if not len(ix):
            continue
        pos = ix[ix.state.eq(BASE)].index.item()
        for ref in REF:
            col = ix[ix.state.eq(ref)].index.item()
            delta = est.at[pos, "score"] - est.at[col, "score"]
            lo, hi = np.quantile(d[:, pos] - d[:, col], [0.025, 0.975])
            dif.append(
                {
                    "output": how,
                    "reference": ref,
                    "difference": delta,
                    "low": lo,
                    "high": hi,
                }
            )
    # A null control independent of the actual predictions.
    random = np.random.default_rng(SEED)
    trial = []
    x = y - y.mean(0)
    gram = x @ x.T
    for _ in range(1000):
        shuffled = swap_test(t, np.arange(len(t)), random)
        left, right = shuffled[i], shuffled[j]
        v = gram[i, left] + gram[j, right] - gram[i, right] - gram[j, left]
        trial.append(means((1 + np.sign(v)) / 2, group).mean())
    signal = credits(i, j, y, y)
    null = {
        "n": len(trial),
        "self": float(signal.mean()),
        "mean": float(np.mean(trial)),
        "low": float(np.quantile(trial, 0.025)),
        "high": float(np.quantile(trial, 0.975)),
    }
    if not (0.48 < null["mean"] < 0.52 and null["self"] == 1):
        raise ValueError("Control failed")
    comp = pd.DataFrame(dif)
    primary = est[est.output.eq("expected") & est.state.eq(BASE)].iloc[0]
    verdict = {
        "overall": bool(primary.score >= 0.55),
        "all_groups": bool(
            min(primary[f"{plate}_{dose}"] for plate in g.PLATES for dose in g.LEVELS)
            > 0.5
        ),
        "above_chance": bool(primary.low > 0.5),
        "beats_controls": bool(comp[comp.output.eq("expected")].low.gt(0).all()),
    }
    verdict["advance"] = all(verdict.values())
    return est, comp, null, verdict


def main(counts, dictionary, check):
    t = choices()
    p = list(models(t))
    table, comp, ctrl, judge = evaluate(t, assay(counts, dictionary), p)
    for name, result in [
        ("matches.csv", table),
        ("paired.csv", comp),
        ("controls.json", ctrl),
        ("decision.json", judge),
    ]:
        g.publish(g.OUT / name, result, check)
    print(
        table[table.output.isin(["expected", "320", str(generate.CAP), "measured"])][
            ["state", "output", "score", "low", "high", "amount", "tied"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(judge)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("counts", type=Path)
    p.add_argument("dictionary", type=Path)
    p.add_argument("--check", action="store_true")
    arg = p.parse_args()
    main(arg.counts, arg.dictionary, arg.check)

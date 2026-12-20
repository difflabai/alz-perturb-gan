"""Compare drug ranks across labs on disease direction. Prespecified follow-up in SPIN_DIRECTION.md."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import spin_observe as obs
import spin_predict as sp
import spin_score as sc
import spin_train as st
from spin_screen import HERE, D, bs, load, read, save

SEED = 20261223
PERM = 9999
AXES = ("complete", "direct", "projected", "generated")
LABS = ("paired", "pooled")


def ranks(z):
    y = rankdata(z, axis=0, nan_policy="raise")
    y -= y.mean(0)
    den = np.linalg.norm(y, axis=0)
    return y / np.where(den > 0, den, np.nan)


def rho(x, y):
    return (ranks(x) * ranks(y)).sum(axis=0)


def grouped(x, y, indices, permutations=0):
    """Spearman per group, weighted by drug count. Draw shared identity permutations across methods."""
    n = sum(map(len, indices))
    w = x.shape[1]
    if n == 0:
        return np.full(w, np.nan), np.full(w, np.nan)
    r = np.zeros(w)
    sim = np.zeros((permutations, w))
    rng = np.random.default_rng(SEED)
    for ix in indices:
        a, b = ranks(x[ix]), ranks(y[ix])
        q = len(ix) / n
        r += q * (a * b).sum(axis=0)
        if permutations:
            which = rng.permuted(np.tile(np.arange(len(ix)), (permutations, 1)), axis=1)
            for k in range(0, permutations, 256):
                j = which[k : k + 256]
                sim[k : k + len(j)] += q * np.einsum("ij,kij->kj", a, b[j])
    p = (1 + (sim >= r - sc.EPS).sum(axis=0)) / (1 + permutations)
    return r, np.where(np.isfinite(r) & (permutations > 0), p, np.nan)


def batch_ids(table):
    return sc.groups(table, "batch")


def analyze(t, x, y, methods):
    """Omit entire families, rerank both sets and reapply the three-drug minimum."""
    if (
        t.inchikey.duplicated().any()
        or x.shape != y.shape
        or x.shape != (len(t), len(methods))
        or not t.index.equals(pd.RangeIndex(len(t)))
        or not np.isfinite(x + y).all()
    ):
        raise ValueError("Direction mismatch")
    indices = batch_ids(t)
    r = rho(x, y)
    b, p = grouped(x, y, indices, PERM)
    omit = []
    for family in t.family.unique():
        keep = t.family.ne(family).to_numpy()
        ix = batch_ids(t[keep].reset_index(drop=True))
        a1, a2 = x[keep], y[keep]
        omit.append([rho(a1, a2), grouped(a1, a2, ix)[0]])
    lo, low_batch = np.min(omit, axis=0)
    return pd.DataFrame(
        {
            "method": methods,
            "n": len(t),
            "families": t.family.nunique(),
            "batches": len(indices),
            "in_batches": sum(map(len, indices)),
            "rho": r,
            "batch_rho": b,
            "batch_p": p,
            "omit_min": lo,
            "omit_batch_min": low_batch,
        }
    )


def op3(cache, panel):
    catalog = bs.catalog()
    base = load("test.csv")
    pair = catalog[catalog.eligible & catalog.inchikey.isin(base.inchikey)]
    keys = pd.Index(pair.inchikey)
    if len(keys) != 16 or not keys.is_unique or not pair.drug.is_unique:
        raise ValueError("Expected 16 matched drugs")
    name, t, x, z = next(st.bl.profiles(cache, panel.gene))
    units = []
    for _, rows in t[t.kind == "test"].groupby("unit"):
        idx = (
            rows.reset_index()
            .set_index("drug", verify_integrity=True)
            .loc[pair.drug, "index"]
        )
        units.append([x[idx], z[idx]])
    data = np.stack(units, axis=1)
    if name != "myeloid" or data.shape != (2, 3, 16, len(panel)):
        raise ValueError("Wrong OP3 panel")
    labels = (
        base.set_index("inchikey").loc[keys, ["family", "parent", "test"]].reset_index()
    )
    labels["drug"] = pair.drug.to_numpy()
    return labels, st.UNIT(data)


def opposition(data, axis):
    """Center by gene panel. Positive values point away from the disease pattern."""
    return -(st.UNIT(data) @ st.UNIT(axis))


def forecast_scores(parts, axis, panel):
    cols = []
    for space in st.SPACES:
        _, mask = st.genes(panel, space)
        a = st.UNIT(axis[mask])
        for method in st.METHODS:
            cols.append(-parts[space][method] @ a)
    return np.stack(cols, axis=1)


def paired_table(labels, modes, op):
    table = labels.copy()
    for j, key in enumerate(LABS):
        for i in range(3):
            table[key + str(i + 1)] = op[j, i]
        table[key] = op[j].mean(axis=0)
    table["all_six"] = (op > 0).all(axis=(0, 1))
    for mode, (ids, t, y) in modes.items():
        if mode == obs.MAIN:
            table["batch"] = t.batch
            table["cells"] = t.cells
        table[mode] = pd.Series(y, index=ids)
    table["both_halves"] = table[["first", "second"]].gt(0).all(axis=1)
    table["consistent"] = table.all_six & table.both_halves
    a = read(HERE / "blood/assay.csv")
    b = read(HERE / "blood/second/exposure.csv")
    for source, columns in [
        (
            a[a.panel == "myeloid"],
            ["above", "share_ok", "all_checks", "passes", "level_and_response"],
        ),
        (b[b.eligible], ["blood_estimate"]),
    ]:
        ref = source.set_index("inchikey", verify_integrity=True).loc[table.inchikey]
        np.testing.assert_array_equal(ref.drug, table.drug)
        table[columns] = ref[columns].to_numpy()
    return table


def decision(stats):
    keys = ["cohort", "axis", "source", "method"]
    data = stats.copy()
    for field in ("rho", "batch_rho", "omit_min", "omit_batch_min", "batch_p"):
        data[field] = pd.to_numeric(data[field], errors="raise")
    by = data.set_index(keys + ["condition"], verify_integrity=True)
    main = by.xs(obs.MAIN, level="condition").copy()
    for mode in ("first", "second"):
        test = by.xs(mode, level="condition")
        main[mode] = test.rho
        main[mode + "_batch"] = test.batch_rho
    main["cut"] = np.where(
        main.index.get_level_values("source") == "OP3", 0.05, 0.05 / 16
    )
    main["agrees"] = main.batch_p.le(main.cut) & main[
        [
            "rho",
            "batch_rho",
            "omit_min",
            "omit_batch_min",
            "first",
            "second",
            "first_batch",
            "second_batch",
        ]
    ].gt(0).all(axis=1)
    return main.reset_index()


def run(cache, folder, check):
    drug, panel, _, predictions, _ = sp.forecast(cache, folder)
    labels, op = op3(cache, panel)
    axes = st.bf.ba.frozen().loc[panel.gene]
    raw = obs.measured(folder)

    def contrasts(c):
        return {k: obs.contrast(*raw, pd.Index(c.inchikey), k) for k in obs.VARIANTS}

    common, external = contrasts(labels), contrasts(drug)
    results = []
    pairs = []
    individual = []
    for cohort, parts in predictions.items():
        for name in AXES:
            axis = axes[f"{cohort}_full_{name}"].to_numpy(float)
            scores = opposition(op, axis)
            z = {k: (i, t, opposition(x, axis)) for k, (i, t, x) in common.items()}
            pairs.append(
                paired_table(labels, z, scores).assign(cohort=cohort, axis=name)
            )
            expected = forecast_scores(parts, axis, panel)
            for source, roster, modes, methods, source_x in [
                ("OP3", labels, z, LABS, scores.mean(axis=1).T),
                ("prediction", drug, external, st.NAMES, expected),
            ]:
                for mode, (ids, t, y) in modes.items():
                    v = roster.iloc[ids].reset_index(drop=True)
                    np.testing.assert_array_equal(t.inchikey, v.inchikey)
                    t = t.assign(family=v.family)
                    x = source_x[ids]
                    if source == "OP3":
                        response = np.repeat(y[:, None], len(methods), axis=1)
                    else:
                        obs_cols = []
                        for space in st.SPACES:
                            _, mask = st.genes(panel, space)
                            obs_cols.append(opposition(y[:, mask], axis[mask]))
                        response = np.repeat(
                            np.stack(obs_cols, axis=1), len(st.METHODS), axis=1
                        )
                        if mode == obs.MAIN:
                            rows = pd.DataFrame(x, columns=methods)
                            rows["inchikey"] = t.inchikey
                            for space, val in zip(st.SPACES, obs_cols, strict=True):
                                rows["observed_" + space] = val
                            individual.append(rows.assign(cohort=cohort, axis=name))
                    results.append(
                        analyze(t, x, response, methods).assign(
                            cohort=cohort, axis=name, source=source, condition=mode
                        )
                    )
    stats = pd.concat(results, ignore_index=True)
    checks = decision(stats)
    save("direction.csv", stats, check)
    save("direction_checks.csv", checks, check)
    save("direction_drugs.csv", pd.concat(pairs, ignore_index=True), check)
    save("direction_forecasts.csv.gz", pd.concat(individual, ignore_index=True), check)
    print(D, len(stats), checks.agrees.sum(), pairs[0].consistent.sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.cache, a.folder, a.check)

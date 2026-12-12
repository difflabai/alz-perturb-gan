"""Paired estimates, held-donor errors and trajectories for the frozen genes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paired import CELLS, ROOT, SEEDS, STEPS, predictions, space_and_root, validated

from reconstruct import class_means, coefficient, empirical  # isort: skip

PRIMARY = "EGFR"
EIGHT = tuple(sorted(["PTK2B", "APP", "EGFR", "ACE", "ABCA1", "INPP5D", "MME", "CR1"]))
PANEL = EIGHT + ("EPHX2", "MAPK14", "PTGDR2", "FYN")
SIMPLE = ("zero", "direct", "direct_shrunk", "empirical", "empirical_shrunk")


def adjusted(x, y, sex, age, width):
    """Standardize sex and age to the combined distribution in strata with overlap."""
    assert len(x) == len(age) == len(sex) == len(y) and width >= 1
    levels = sorted(set(zip(sex, age // width, strict=True)))
    changes = []
    weights = []
    for s, a in levels:
        subset = (sex == s) & (age // width == a)
        index = [subset & (y == k) for k in [0, 1]]
        if all(k.any() for k in index):
            changes.append(x[index[1]].mean(0) - x[index[0]].mean(0))
            weights.append(subset.sum())
    if not weights:
        raise ValueError("No age and sex overlap")
    return sum(weights), np.average(changes, weights=weights, axis=0)


def bootstrap(x, y, draws=5000):
    """Use a common set of donor draws for both cell types, all genes and paired differences."""
    assert len(x) == len(y) and set(y) == {0, 1}
    rng = np.random.default_rng(20261212)
    groups = []
    for k in (0, 1):
        arr = x[y == k]
        rows = rng.integers(len(arr), size=(draws, len(arr)))
        groups.append(
            np.concatenate([arr[a].mean(1) for a in np.array_split(rows, 25)])
        )
    return groups


def observed(xx, y, sex, age, fold):
    cells = [xx[k].loc[:, list(PANEL)].to_numpy(float) for k in CELLS]
    pair = cells[1] - cells[0]
    x = np.stack([*cells, pair], axis=1)
    a, b = bootstrap(x, y)
    means = [x[y == i].mean(0) for i in (0, 1)]
    detected = [(x[y == i] > 0).mean(0) for i in (0, 1)]
    count, adj = adjusted(x, y, sex, age, 1)
    count5, adj5 = adjusted(x, y, sex, age, 5)
    pop = np.asarray([a, b, b - a])
    lo, hi = np.quantile(pop, [0.025, 0.975], axis=1)
    truth = means[1] - means[0]
    held = np.array(
        [
            x[(fold == i) & (y == 1)].mean(0) - x[(fold == i) & (y == 0)].mean(0)
            for i in range(3)
        ]
    )
    rows = []
    for i, cell in enumerate([*CELLS, "within_donor"]):
        for j, gene in enumerate(PANEL):
            rows.append(
                {
                    "gene": gene,
                    "cell": cell,
                    "control": means[0][i, j],
                    "control_low": lo[0, i, j],
                    "control_high": hi[0, i, j],
                    "case": means[1][i, j],
                    "case_low": lo[1, i, j],
                    "case_high": hi[1, i, j],
                    "fraction_positive_control": detected[0][i, j],
                    "fraction_positive_case": detected[1][i, j],
                    "delta": truth[i, j],
                    "low": lo[2, i, j],
                    "high": hi[2, i, j],
                    "n_overlap": count,
                    "adjusted": adj[i, j],
                    "n_five_year": count5,
                    "adjusted_five_year": adj5[i, j],
                    "positive_folds": int((held[:, i, j] > 0).sum()),
                    "negative_folds": int((held[:, i, j] < 0).sum()),
                    "consistent_increase": bool(
                        (held[:, i, j] > 0).all() and lo[2, i, j] > 0 and adj[i, j] > 0
                    ),
                }
            )
    return pd.DataFrame(rows)


def forecasts(train, z, x, y, donor, gens):
    beta = coefficient(z[train], x[train])
    yield "zero", 0, np.zeros(x.shape[1])
    for key, u in [("direct", x[train]), ("empirical", z[train] @ beta)]:
        groups = class_means(u, y[train], donor[train])
        d = empirical(groups)
        yield key, 0, d
        yield key + "_shrunk", 0, empirical(groups, True) * d
    for method in ("conditional", "separate"):
        for step in STEPS:
            p = np.mean([g[method][step].mean(1) for g in gens], axis=0)
            yield method, step, (p[1] - p[0]) @ beta


def evaluate(xx, y, fold, receipt):
    rows = []
    details = []
    parts = []
    for i in range(3):
        train, test = fold != i, fold == i
        parts.append(
            {
                "fold": i,
                "train_case": int(y[train].sum()),
                "train_control": int((1 - y[train]).sum()),
                "held_case": int(y[test].sum()),
                "held_control": int((1 - y[test]).sum()),
            }
        )
        for cell in CELLS:
            matrix = xx[cell]
            s, center, root = space_and_root(matrix, y, fold, receipt, cell, i)
            np.testing.assert_array_equal(s.test, np.flatnonzero(test))
            gens = [predictions(s, root, seed) for seed in SEEDS]
            z = (matrix.loc[:, s.genes].to_numpy(float) - center) @ s.dual
            np.testing.assert_allclose(z, s.coord, rtol=1e-5, atol=1e-5)
            x = matrix.to_numpy(float)
            truth = x[test & (y == 1)].mean(0) - x[test & (y == 0)].mean(0)
            pos = matrix.columns.get_indexer(PANEL)
            assert pos.min() >= 0
            indices = {
                PRIMARY: [pos[PANEL.index(PRIMARY)]],
                "eight": pos[: len(EIGHT)],
                "all": np.arange(len(truth)),
            }
            for method, step, p in forecasts(train, z, x, y, s.donor, gens):
                assert p.shape == truth.shape and np.isfinite(p + truth).all()
                key = {"cell": cell, "fold": i, "method": method, "step": step}
                for gene, col in zip(PANEL, pos, strict=True):
                    details.append(
                        dict(
                            **key,
                            gene=gene,
                            used_in_pca=gene in s.genes,
                            prediction=p[col],
                            observed=truth[col],
                        )
                    )
                for scope, cols in indices.items():
                    rows.append(
                        dict(
                            **key,
                            scope=scope,
                            genes=len(cols),
                            mse=np.mean((p[cols] - truth[cols]) ** 2),
                            same_sign=int((p[cols] * truth[cols] > 0).sum()),
                        )
                    )
    return pd.DataFrame(rows), pd.DataFrame(details), pd.DataFrame(parts)


def summarize(rows):
    group = rows.groupby(["cell", "scope", "method", "step"])
    results = group.agg(
        mse=("mse", "mean"), signs=("same_sign", "sum"), folds=("fold", "nunique")
    ).reset_index()
    assert (results.folds == 3).all() and len(rows) == 3 * len(results)
    verdict = []
    for cell in CELLS:
        table = results[(results.cell == cell) & results.step.isin([0, STEPS[-1]])]
        selected = table[table.method == "separate"].set_index("scope")
        lower = table[table.method.isin(SIMPLE)].groupby("scope").mse.min()
        flags = {k: bool(selected.at[k, "mse"] < lower[k]) for k in lower.index}
        signs = int(selected.at[PRIMARY, "signs"])
        verdict.append(
            {
                "cell": cell,
                "better_EGFR": flags[PRIMARY],
                "better_eight": flags["eight"],
                "better_all": flags["all"],
                "same_sign": signs,
                "passes": flags[PRIMARY] and flags["eight"] and signs == 3,
            }
        )
    return results, pd.DataFrame(verdict)


def main(folder, write):
    frozen = pd.read_csv(ROOT.parent / "two_releases.csv.gz")
    assert tuple(sorted(frozen.loc[frozen.both_5, "gene"])) == EIGHT
    xx, y, sex, age, fold, receipt = validated(folder)
    paired = observed(xx, y, sex, age, fold)
    errors, genes, splits = evaluate(xx, y, fold, receipt)
    scores, decision = summarize(errors)
    for name, frame in {
        "paired": paired,
        "errors": errors,
        "genes": genes,
        "folds": splits,
        "scores": scores,
        "decision": decision,
    }.items():
        path = ROOT / (name + ".csv")
        if write:
            frame.to_csv(path, index=False, float_format="%.17g")
        pd.testing.assert_frame_equal(
            frame, pd.read_csv(path), check_dtype=False, rtol=1e-10, atol=1e-12
        )
    print(decision.to_string(index=False))
    print(paired.loc[paired.gene == PRIMARY].round(6).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    main(a.data, a.write)

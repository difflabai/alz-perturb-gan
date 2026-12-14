"""External binding transfer and transparent dose-context checks."""

import argparse
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import spearmanr

from forecast import CLINICAL, DIGEST, HERE, METHODS, SEED, identities, save, verify


def outcomes(folder):
    b = openpyxl.load_workbook(
        verify(folder / CLINICAL, DIGEST), read_only=True, data_only=True
    )
    try:
        sheet = b["S Data 2"]
        cols = [
            "peak_source",
            "total_uM",
            "ppb_source",
            "relation",
            "ppb",
            "free_uM",
            "from_parent",
        ]
        data = pd.DataFrame(
            sheet.iter_rows(min_row=4, min_col=11, max_col=17, values_only=True),
            columns=cols,
        )
    finally:
        b.close()
    data["row"] = np.arange(4, 4 + len(data))
    assert len(data) == 1958
    assert data.relation.dropna().isin(["=", "<", ">"]).all()
    id_table = identities(folder)
    tab = id_table.merge(data, validate="one_to_one")
    tab["fu"] = 1 - tab.ppb / 100
    tab["exact"] = tab.relation.eq("=") & tab.fu.gt(0) & tab.fu.le(1)
    tab["copied"] = tab.from_parent.eq("yes")
    tab["agrees"] = np.isclose(
        tab.free_uM, tab.total_uM * tab.fu, rtol=1e-6, atol=1e-12
    )
    tab["usable"] = tab.exact & ~tab.copied & tab.agrees & tab.free_uM.gt(0)
    tab["duplicate"] = tab.key.duplicated(keep=False)
    tab["censoring"] = tab.groupby("key").relation.transform(
        lambda s: s.isin(["<", ">"]).any()
    )
    tab["logfu"] = np.log10(tab.fu.where(tab.exact))
    audit = pd.DataFrame(
        [
            {
                "rows": len(data),
                "binding": int(data.ppb.notna().sum()),
                "reported_free": int(data.free_uM.notna().sum()),
                "parent_copied": int(data.from_parent.eq("yes").sum()),
                "identified": len(tab),
                "agrees": int(tab.agrees.sum()),
                "exact": int(tab.exact.sum()),
                "usable": int(tab.usable.sum()),
            }
        ]
    )
    return tab, audit


def group_scores(x):
    G = x.groupby("key", sort=True)
    return G.agg(
        logfu=("logfu", "median"),
        scaffold=("group", "first"),
        records=("row", "size"),
        duplicate=("duplicate", "any"),
        censoring=("censoring", "any"),
        sources=("ppb_source", "nunique"),
    )


def scores(d):
    observed = d.logfu.to_numpy()
    pred = np.log10(d[list(METHODS)].to_numpy())
    abs_error = np.abs(pred - observed[:, None])
    groups, inv = np.unique(d.scaffold.to_numpy(), return_inverse=True)
    counts = np.bincount(inv)
    error_sums = np.stack([np.bincount(inv, weights=e) for e in abs_error.T], axis=1)
    diff = error_sums - error_sums[:, [-1]]
    rng = np.random.default_rng(SEED)
    replicates = []
    for _ in range(100):
        s = rng.integers(len(groups), size=(100, len(groups)))
        replicates.append(diff[s].sum(axis=1) / counts[s].sum(axis=1, keepdims=True))
    low, high = np.quantile(np.vstack(replicates), [0.025, 0.975], axis=0)
    result = []
    for j, method in enumerate(METHODS):
        e = abs_error[:, j]
        result.append(
            {
                "model": method,
                "test": len(e),
                "groups": len(groups),
                "mae_log": e.mean(),
                "geometric_error": 10 ** e.mean(),
                "within_three": int((e <= np.log10(3)).sum()),
                "over_ten": int((pred[:, j] - observed > 1).sum()),
                "under_ten": int((pred[:, j] - observed < -1).sum()),
                "rho": spearmanr(pred[:, j], observed).statistic
                if np.ptp(pred[:, j]) > 0
                else np.nan,
                "gain_ridge": e.mean() - abs_error[:, -1].mean(),
                "lower": low[j],
                "upper": high[j],
            }
        )
    return pd.DataFrame(result)


def qualification(table):
    q = table.set_index("model")
    r = q.loc["ridge"]
    return {
        "above_baselines": q.drop("ridge").lower.gt(0).all(),
        "threefold": r.within_three / r.test >= 0.8,
        "overestimation": r.over_ten / r.test < 0.05,
    }


def external(t, panel, pred):
    eligible = t[t.exact & ~t.key.isin(panel.key)]
    g = group_scores(eligible)
    results = []
    for size, chunk in pred.groupby("train_n"):
        d = g.join(chunk.set_index("key"), how="left", validate="one_to_one")
        assert d.ridge.notna().all()
        tests = {"primary": d}
        if size == pred.train_n.max():
            tests.update(
                low_similarity=d[d.max_tc < 0.5],
                single_record=d[~d.duplicate & ~d.censoring],
            )
            annotated = d.reset_index()
        for label, part in tests.items():
            results.append(scores(part).assign(subset=label, training=size))
    table = pd.concat(results, ignore_index=True)
    decision = qualification(
        table[table.subset.eq("primary") & table.training.eq(pred.train_n.max())]
    )
    return annotated, table, pd.DataFrame([decision])


def exposures(t, panel, pred):
    cols = [
        "key",
        "name",
        "row",
        "full",
        "total_uM",
        "free_uM",
        "fu",
        "relation",
        "copied",
        "peak_source",
        "ppb_source",
        "usable",
        "duplicate",
        "agrees",
    ]
    match = panel.merge(
        t[cols].rename(columns={"name": "clinical", "full": "clinical_key"}),
        on="key",
        how="left",
    )
    match["exact_structure"] = match.full.eq(match.clinical_key)
    primary = match.usable.eq(True) & match.exact_structure & match.duplicate.eq(False)
    # Full structure identity alone cannot validate a parent peak for a
    # rapidly converted prodrug. Keep the source row and flag for review.
    match["source_match"] = primary
    match["check_metabolite"] = match.name.str.lower().isin(
        ["leflunomide", "nabumetone"]
    )
    primary = primary & ~match.check_metabolite
    match["matched_peak"] = primary
    match["nominal_over_total"] = match.nominal_nM / (
        1000 * match.total_uM.where(primary)
    )
    f = match.free_uM.where(primary)
    for label, scale in [("free", 1.0), ("lower_free", 1 / 3), ("higher_free", 3.0)]:
        # Free drug cannot exceed total. Hold total measured peak fixed.
        peak = np.minimum(match.total_uM, f * scale)
        match["nominal_over_" + label] = match.nominal_nM / (1000 * peak)
    calc = match.nominal_over_higher_free
    match["over_ten_even_high"] = np.where(
        calc.notna(), calc.gt(10).astype(float), np.nan
    )
    keys = panel[["key", "name"]].drop_duplicates("key")
    forecasts = keys.merge(pred[pred.fraction.eq(1)], validate="one_to_one")
    assert len(forecasts) == len(keys)
    return match, forecasts


def main(folder, write):
    t, a = outcomes(folder)
    p = pd.read_csv(HERE / "panel.csv")
    pred = pd.read_csv(HERE / "forecasts.csv")
    assert pred.groupby("train_n").size().nunique() == 1 and pred.key.nunique() == 1971
    annot, table, status = external(t, p, pred)
    margin, estimates = exposures(t, p, pred)
    for k, v in [
        ("clinical", a),
        ("binding", annot),
        ("metrics", table),
        ("qualification", status),
        ("margins", margin),
        ("hypotheses", estimates),
    ]:
        save(k, v, write)
    print(a.to_string(index=False))
    print(table[table.training.eq(pred.train_n.max())].round(4).to_string(index=False))
    print(status.to_string(index=False))
    print(margin.groupby("disease")[["matched_peak", "over_ten_even_high"]].sum())
    print("Matched exact parents", margin[margin.matched_peak].key.nunique())
    print(
        "Check flags",
        margin.loc[margin.row.notna() & ~margin.matched_peak, "name"].unique(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    main(a.folder, a.write)

"""Evaluate frozen forecasts and tabulate direct measurements for previously ranked drugs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catalogue import STUDY

ROOT = Path(__file__).resolve().parent
METHODS = ["median", "direct", "ridge", "local_median", "primary", "challenger"]


def write(frame, name):
    frame.to_csv(ROOT / name, index=False, float_format="%.12g")


def flag(values):
    return values < np.log2(0.9) if STUDY == "alz" else values <= -1


def evaluate():
    coverage = pd.read_csv(ROOT / "coverage.csv")
    frozen = pd.read_csv(ROOT / "forecasts.csv")
    observed = pd.read_csv(ROOT / "outcomes.csv")
    if set(observed.point) != set(frozen.point):
        raise ValueError("different forecast and outcome panels")
    test = frozen.merge(observed, on="point", validate="one_to_one")
    identities = (
        coverage.loc[coverage.fold == 4].drop_duplicates("point").set_index("point")
    )
    label = "family" if STUDY == "alz" else "scaffold"
    test["chemical_group"] = test.point.map(identities[label])
    if test.chemical_group.isna().any():
        raise ValueError("missing chemical group for uncertainty estimates")
    methods = list(METHODS)
    if STUDY == "alz":
        test["chemical_neighbors"] = np.log2(
            test.point.map(identities.neighbor_survival)
        )
        methods.append("chemical_neighbors")
    if not np.isfinite(test[methods + ["target"]].to_numpy()).all():
        raise ValueError("nonfinite evaluated value")
    test["name"] = test.point.map(identities.name)
    write(test, "scored.csv")
    err = test[methods].sub(test.target, axis=0).abs()
    by_group = err.groupby(test.chemical_group, sort=True)
    totals = by_group.sum().to_numpy()
    sizes = by_group.size().to_numpy()
    rng = np.random.default_rng(261206)
    use = rng.integers(len(sizes), size=(4000, len(sizes)))
    bootstrap = totals[use].sum(axis=1) / sizes[use].sum(axis=1)[:, None]
    differences = bootstrap[:, methods.index("primary"), None] - bootstrap
    truth = flag(test.target)
    rows = []
    for i, method in enumerate(methods):
        alarm = flag(test[method])
        tp = int((alarm & truth).sum())
        lo, hi = np.quantile(differences[:, i], [0.025, 0.975])
        rows.append(
            {
                "method": method,
                "n": len(test),
                "groups": len(sizes),
                "mae": err[method].mean(),
                "group_balanced_mae": (totals[:, i] / sizes).mean(),
                "primary_minus_method": err.primary.mean() - err[method].mean(),
                "paired_lo": lo,
                "paired_hi": hi,
                "tp": tp,
                "fp": int((alarm & ~truth).sum()),
                "fn": int((~alarm & truth).sum()),
                "tn": int((~alarm & ~truth).sum()),
                "precision": tp / alarm.sum() if alarm.any() else np.nan,
                "sensitivity": tp / truth.sum() if truth.any() else np.nan,
            }
        )
    score = pd.DataFrame(rows).set_index("method")
    write(score.reset_index(), "comparison.csv")
    references = [m for m in methods if m not in {"primary", "challenger"}]
    decision = {
        "development_parents": len(pd.read_csv(ROOT / "development.csv")),
        "reserved_parents": len(test),
        "reserved_chemical_groups": len(sizes),
        "observed_below_floor": int(truth.sum()),
        "primary_beats_all_baselines": bool(
            (score.loc[references, "primary_minus_method"] < 0).all()
        ),
    }
    if STUDY == "alz":
        market = coverage[coverage.group.eq("reviewed market")].copy()
        panel = market[market.joint_hits_among_five_neighbors.gt(0)].copy()
        actual = coverage[
            coverage.group.eq("neuronal assay") & coverage.primary_proxy.notna()
        ].drop_duplicates("point")
        low = actual.primary_proxy.le(-1)
        decision.update(
            market_rows=len(market),
            market_measured=int(market.primary_proxy.notna().sum()),
            amyloid_joint_measured=int(actual.joint.eq(True).sum()),
            amyloid_joint_broad_flag=int((actual.joint.eq(True) & low).sum()),
            broad_flag=int(low.sum()),
            broad_flag_low_neuronal_count=int((low & flag(actual.target)).sum()),
            broad_and_neuronal_measured=len(actual),
        )
        measure = "proxy"
    else:
        panel = coverage[coverage.group.notna()].copy()
        measure = "target"
    a, b = "primary_" + measure, "secondary_" + measure
    pair = coverage.dropna(subset=[a, b]).drop_duplicates("point").copy()
    # PRISM consistency uses a common half-abundance threshold in both runs.
    decision.update(
        panel_rows=len(panel),
        panel_primary=int(panel[a].notna().sum()),
        panel_secondary=int(panel[b].notna().sum()),
        repeat_paired=len(pair),
        repeat_both_low=int((pair[a].le(-1) & pair[b].le(-1)).sum()),
        repeat_primary_only_low=int((pair[a].le(-1) & pair[b].gt(-1)).sum()),
        repeat_secondary_only_low=int((pair[a].gt(-1) & pair[b].le(-1)).sum()),
        repeat_neither_low=int((pair[a].gt(-1) & pair[b].gt(-1)).sum()),
    )
    write(panel.sort_values("rank"), "panel.csv")
    (ROOT / "decision.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    evaluate()

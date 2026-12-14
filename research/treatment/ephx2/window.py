"""Quantify what a measured human central exposure would need to establish for EC5026."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KP = HERE.parent / "brain_exposure"
MODELS = ("one", "median", "nearest", "ridge")


def estimates(folder):
    sys.path.insert(0, str(KP))
    try:
        from inputs import parent
        from predict import METHODS, aggregate, fit
        from registry import registry
    finally:
        sys.path.pop(0)
    assert METHODS == MODELS
    data, used = registry(folder)
    tr = aggregate(data[data.reason.eq("train")])
    panel = (
        pd.read_csv(HERE / "panel.csv")
        .query('role=="reference"')[["name", "key", "smiles"]]
        .copy()
    )
    assert not set(panel.key) & (set(tr.key) | set(used.key))
    panel["parent"] = panel.smiles.map(lambda x: parent(x)[1])
    assert panel.parent.map(lambda x: parent(x)[0]).equals(panel.key)
    out = fit(tr, panel)
    recorded = pd.read_csv(KP / "by_drug.csv")
    # Descriptive sensitivity to earlier transfer errors. The molecules,
    # donors and matrices do not justify a prediction interval for brain.
    err = recorded.ridge_error_log10.to_numpy()
    assert len(err) == 32 and (err >= 0).all()
    factor = 10 ** np.sort(err)[int(np.ceil(0.9 * len(err))) - 1]
    out["stress_factor"] = factor
    out["smaller_ratio"] = out.ridge / factor
    out["larger_ratio"] = out.ridge * factor
    return out.drop(columns=["parent", "smiles"])


def exposure(pks, assays, ratios):
    # Clinical study concentrations are total geometric means. The free
    # fraction is a sponsor's value in WO2025235691A1 paragraph [0389].
    fu = 0.025
    ec = assays[assays.name.eq("EC5026") & assays.ok]
    assert len(ec) == 2 and ec.relation.eq("=").all()
    assert ec.assay.is_unique and (ec.nm > 0).all()
    assert pks.study_mg.is_unique
    assert all(np.isfinite(ratios[k]) and ratios[k] > 0 for k in MODELS)
    rows = []
    for r in pks.itertuples():
        peak = r.geometric_total_peak_nM
        assert peak > 0 and r.geometric_total_auc48_ng_h_ml > 0
        mw = r.geometric_total_peak_ng_ml * 1000.0 / peak
        assert abs(mw - 405.4) < 0.1
        average = r.geometric_total_auc48_ng_h_ml / 48.0 * 1000.0 / mw
        # Average of an observed interval and a time-specific peak have
        # different interpretations. Ratios below are sensitivity cases.
        for period, total in (("peak", peak), ("mean_48h", average)):
            for name, goal in [(a.assay, a.nm) for a in ec.itertuples()] + [
                ("nominal_challenge", 100.0)
            ]:
                entry = {
                    "study_group": r.study_mg,
                    "subjects": r.n,
                    "period": period,
                    "reference": name,
                    "benchmark_nM": goal,
                    "total_plasma_nM": total,
                    "assumed_fu": fu,
                    "implied_free_plasma_nM": total * fu,
                    "central_ratio_needed": goal / (fu * total),
                }
                for k in [*MODELS, "smaller_ratio", "larger_ratio"]:
                    entry[k + "_fold"] = ratios[k] * fu * total / goal
                rows.append(entry)
    return pd.DataFrame(rows)


def main(folder, write):
    ratios = estimates(folder)
    pk = pd.read_csv(HERE / "human.csv")
    assays = pd.read_csv(HERE / "binding.csv")
    row = ratios.set_index("name").loc["EC5026"]
    out = exposure(pk, assays, row)
    for name, df in [("predicted_ratios", ratios), ("window", out)]:
        path = HERE / (name + ".csv")
        body = df.to_csv(index=False, float_format="%.10g")
        if write:
            path.write_text(body)
        else:
            assert path.read_text() == body
    print(ratios.drop(columns=["key", "nearest_key"]).round(3).to_string(index=False))
    cols = [
        "study_group",
        "period",
        "reference",
        "implied_free_plasma_nM",
        "central_ratio_needed",
        "ridge_fold",
        "smaller_ratio_fold",
        "larger_ratio_fold",
    ]
    print(
        out[out.study_group.eq(pk.study_mg.max())][cols].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    main(args.folder, args.write)

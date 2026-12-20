"""Evaluate locked choices and exact same-dose drug identity on the same wells."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

import blood_axes as ba
import blood_choose as ch
import blood_data as bd
import blood_lab as bl
from blood_data import B

READ = "measured_other_two"


def recognition(reference, forecast):
    cos = ba.unit(reference) @ ba.unit(forecast).T
    match = cos.diagonal()
    if cos.shape != (len(match), len(match)) or len(match) < 2:
        raise ValueError("Incomplete identity set")
    win = (cos < match[:, None]).sum(1)
    tie = (cos == match[:, None]).sum(1) - 1
    percentile = (win + tie * 0.5) / (len(match) - 1)
    return percentile, match, np.max(cos, axis=1) == match


def identify(axes, compounds, values, panel, t, x, eligible):
    keys = compounds.loc[compounds.drug.isin(eligible), ["drug", "inchikey"]]
    obs = {}
    scores = []
    for who, a in t[t.kind.eq("test")].groupby("unit"):
        obs[who] = x[
            a.reset_index()
            .set_index("drug", verify_integrity=True)
            .loc[keys.drug, "index"]
            .values
        ]
    if len(obs) != 3 or len(keys) != len(eligible):
        raise ValueError("Unbalanced donor coverage")
    forecasts = {state: v[keys.index] - v[-1] for state, v in values.items()}
    ref = axes[ch.REF].to_numpy()
    for who, actual in obs.items():
        measured = ch.opposition(actual, ref)
        others = [obs[q] for q in obs if q != who]
        for state, forecast in {**forecasts, READ: np.mean(others, 0)}.items():
            accuracy, match, first = recognition(actual, forecast)
            predicted = ch.opposition(forecast, ref)
            # Keep opposition using the same measured target separate from recognition.
            rr = pd.DataFrame(
                {
                    "panel": panel,
                    "unit": who,
                    "starter": state,
                    "drug": keys.drug.to_numpy(),
                    "inchikey": keys.inchikey.to_numpy(),
                    "identification": accuracy,
                    "highest": first,
                    "cosine": match,
                    "opposition": measured,
                    "predicted": predicted,
                }
            )
            scores.append(rr)
    return pd.concat(scores, ignore_index=True)


def summarize(table):
    records = []
    for (panel, who, state), g in table.groupby(["panel", "unit", "starter"]):
        records.append(
            {
                "panel": panel,
                "unit": who,
                "starter": state,
                "n": len(g),
                "accuracy": g.identification.mean(),
                "highest": g.highest.sum(),
                "cosine": g.cosine.mean(),
                "rho": spearmanr(g.opposition, g.predicted).statistic,
            }
        )
    return pd.DataFrame(records)


def budget(orders, lab):
    out = []
    work = []
    trials = lab[lab.enough].set_index("inchikey", verify_integrity=True)
    if len(trials) != 121:
        raise ValueError("Budget changed")
    positives = int(trials.passes.sum())
    for n, table in orders.groupby("train"):
        top = set(table.loc[table.method.eq(ch.METHOD) & table.picked, "inchikey"])
        for method, q in table.groupby("method"):
            eligible = q[q.eligible]
            if set(eligible.inchikey) != set(trials.index):
                raise ValueError("Different eligible list")
            chosen = eligible[eligible.picked]
            if len(chosen) != ch.N:
                raise ValueError("Budget changed")
            u = trials.loc[chosen.inchikey]
            count = int(u.passes.sum())
            out.append(
                {
                    "train": n,
                    "method": method,
                    "primary_set": method in ch.MAIN,
                    "available": len(trials),
                    "positive_pool": positives,
                    "budget": ch.N,
                    "repeated": u.repeats.sum(),
                    "plate_ok": u.plate_repeats.sum(),
                    "hits": count,
                    "roster": u.roster.sum(),
                    "in_range": u.in_range.sum(),
                    "hit_and_range": u.level_and_response.sum(),
                    "expected": ch.N * positives / len(trials),
                    "tail": hypergeom.sf(count - 1, len(trials), positives, ch.N),
                    "shared": len(top & set(chosen.inchikey)),
                    "continuous": spearmanr(
                        eligible.forecast, trials.loc[eligible.inchikey, "mean"]
                    ).statistic
                    if method != "alphabetical"
                    else np.nan,
                }
            )
            if method in ch.MAIN:
                work.append(
                    chosen[["train", "method", "rank", "inchikey", "forecast"]].join(
                        u, on="inchikey", validate="1:1"
                    )
                )
    return pd.DataFrame(out), pd.concat(work, ignore_index=True)


def conclusion(summary):
    out = []
    for n, g in summary[summary.primary_set].groupby("train"):
        primary = g[g.method == ch.METHOD].iloc[0]
        alternatives = g[g.method != ch.METHOD]
        if set(alternatives.method) != set(ch.MAIN) - {ch.METHOD}:
            raise ValueError("Baseline not tested")
        best = int(alternatives.hits.max())
        diff = primary.hits - best
        out.append(
            {
                "train": n,
                "model": primary.hits,
                "best_alternative": best,
                "gain": diff,
                "tail": primary["tail"],
                "lab_gate": diff >= 2 and primary["tail"] <= 0.05,
            }
        )
    return pd.DataFrame(out)


def run(folder, check):
    axes, compounds, values, orders, _cutoff = ch.frozen()
    # Recheck measured tables against the counts and controls before counting hits.
    bl.run(folder, True)
    data = pd.read_csv(
        B / "assay.csv",
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
    )
    summary, work = budget(orders, data.loc[data.panel == bl.MAIN])
    bd.publish("yields.csv", summary, check)
    bd.publish("results.csv", work, check)
    ident = []
    for panel, t, mat, _ in bl.profiles(folder, axes.index):
        drugs = set(data.loc[(data.panel == panel) & data.enough, "drug"])
        ident.append(identify(axes, compounds, values, panel, t, mat, drugs))
    scores = pd.concat(ident, ignore_index=True)
    bd.publish("identity.csv.gz", scores, check)
    bd.publish("recognition.csv", summarize(scores), check)
    result = conclusion(summary)
    bd.publish("filter_result.csv", result, check)
    print(result.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)

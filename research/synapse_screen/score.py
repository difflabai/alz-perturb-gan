"""Score frozen queues, retain unresolved retests and compare error by compound."""

import argparse

import pandas as pd

from forecast import GROUP, rank
from source import HERE, KEYS, outcomes, save_table


def hits(frame, level):
    return (
        (frame.target_map2 >= level)
        & (frame.target_synapses >= level)
        & (frame.target_b3t >= 0)
    )


def results():
    pred = pd.read_csv(HERE / "forecasts.csv", keep_default_na=False)
    frozen = pd.read_csv(HERE / "frozen_queues.csv", keep_default_na=False)
    answer = outcomes(pred.chemical.unique())
    rows = pred.merge(answer, on=KEYS, how="left", validate="many_to_one")
    qc = []
    scores = []
    chosen = []
    for key, g in rows.groupby(GROUP, dropna=False):
        method = dict(zip(GROUP, key))
        measured = g[g.target_score.notna()].copy()
        measured["ae"] = abs(measured.forecast - measured.target_score)
        for dose, obs in [("both", measured), *list(measured.groupby("dose_uM"))]:
            qc.append(
                dict(
                    **method,
                    dose=dose,
                    compounds=obs.chemical.nunique(),
                    pairs=len(obs),
                    compound_mae=obs.groupby("chemical").ae.mean().mean(),
                    pair_mae=obs.ae.mean(),
                    bias=(obs.forecast - obs.target_score).mean(),
                )
            )
        for pool, eligible in [("full", g), ("measured", measured)]:
            for check in (True, False):
                queue = rank(eligible, check)
                if pool == "full":
                    kf = frozen
                    for col, val in method.items():
                        kf = kf[kf[col] == val]
                    kf = kf[kf.require_cell_count == check].sort_values("rank")
                    assert list(kf[KEYS].itertuples(index=False, name=None)) == list(
                        queue[KEYS].itertuples(index=False, name=None)
                    )
                threshold_levels = (20, 30, 40) if check else (30,)
                for budget in (5, 10):
                    top = queue.head(budget)
                    for threshold in threshold_levels:
                        passed = hits(top, threshold).sum()
                        missing = top.target_score.isna().sum()
                        scores.append(
                            dict(
                                **method,
                                pool=pool,
                                require_cell_count=check,
                                slots=budget,
                                threshold=threshold,
                                selected=len(top),
                                confirmed=passed,
                                failed=len(top) - passed - missing,
                                unknown=missing,
                                possible=passed + missing,
                            )
                        )
                if check and (
                    method["method"] != "particlegan"
                    or (
                        method["setting"] == "primary"
                        and method["seed"] == "both"
                        and method["step"] == 3000
                        and method["mass"] == 0.05
                    )
                ):
                    chosen.append(queue.head(10).assign(pool=pool))
    ref = rows[rows.method == "direct"]
    random = []
    for pool, eligible in [
        ("full", ref),
        ("measured", ref.dropna(subset=["target_score"])),
    ]:
        for check in (True, False):
            valid = eligible[eligible.cux2 >= 0].copy() if check else eligible.copy()
            valid["confirmed"] = hits(valid, 30)
            valid["unknown"] = valid.target_score.isna()
            rates = valid.groupby("chemical")[["confirmed", "unknown"]].mean().mean()
            for budget in (5, 10):
                count = min(budget, valid.chemical.nunique())
                random.append(
                    {
                        "pool": pool,
                        "require_cell_count": check,
                        "slots": budget,
                        "compounds": valid.chemical.nunique(),
                        "doses": len(valid),
                        "selected": count,
                        "expected_confirmed": count * rates.confirmed,
                        "expected_unknown": count * rates.unknown,
                        "expected_possible": count * (rates.confirmed + rates.unknown),
                    }
                )
    return [
        (pd.DataFrame(qc), "errors.csv"),
        (pd.DataFrame(scores), "queues_scored.csv"),
        (pd.concat(chosen), "selected.csv"),
        (pd.DataFrame(random), "random.csv"),
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    for df, name in results():
        save_table(df, name, a.write)

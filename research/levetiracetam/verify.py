"""Independently check the held-out fits, reconstructed patient scores and uncertainty."""

import json
from itertools import product
from unittest.mock import patch

import numpy as np
from scipy import stats
from study import ROOT, participants, training


def load(name):
    return json.loads((ROOT / name).read_text())


def verify():
    rows = participants()
    out = load("results.json")
    pred = load("forecasts.json")
    for fold in range(4):
        ids, g, y = training(fold)
        scrubbed = [
            {**r, "placebo": 999, "drug": -999} if r["fold"] == fold else r
            for r in rows
        ]
        with patch("study.participants", return_value=scrubbed):
            ids2, g2, y2 = training(fold)
        assert ids == ids2 and np.array_equal(g, g2) and np.array_equal(y, y2)
        for v in ("primary", "challenger"):
            arms = []
            for seed in (22, 251):
                stem = f"fold{fold}-{v}-{seed}"
                f = load(f"fits/{stem}.json")
                assert f["training_rows"] == ids
                with np.load(
                    ROOT / f"weights/{stem}.npz", allow_pickle=False
                ) as weights:
                    draws = weights["draws"]
                    assert draws.shape == (2, 4096)
                    arms.append(
                        np.column_stack((draws.mean(axis=1), (draws > 0).mean(axis=1)))
                    )
            expected = np.mean(arms, axis=0)
            for p in pred:
                if p["fold"] == fold:
                    assert p["row"] not in ids and np.allclose(
                        list(p["predictions"][v].values()), expected[p["epi"]]
                    )
    delta = np.array([r["drug"] - r["placebo"] for r in rows])
    epi = np.array([r["epi"] for r in rows], dtype=bool)
    reg = load("registered.json")["lev_ad"]
    for label, idx in [
        ("Changes in Stroop Interference Naming", np.ones(len(rows), bool)),
        ("Stroop Interference in AD With Epileptiform Activity", epi),
    ]:
        assert reg[label]["n"] == idx.sum() and reg[label]["net"] == round(
            delta[idx].mean(), 1
        )
    assert np.isclose(
        stats.ttest_ind(delta[epi], delta[~epi], equal_var=False).pvalue,
        out["lev_ad"]["interaction"]["p_two_sided"],
    )
    for m in pred[0]["predictions"]:
        means = np.array([r["predictions"][m]["mean"] for r in pred])
        probs = np.array([r["predictions"][m]["positive"] for r in pred])
        assert np.allclose(
            [
                np.linalg.norm(means - delta, 1) / len(rows),
                np.square(np.linalg.norm(probs - (delta > 0))) / len(rows),
            ],
            list(out["lev_ad"]["scores"][m].values()),
        )
    h = load("hope_scores.json")
    for group, arms in h["figure_S2"].items():
        for cut, obs in out["hope4mci"][group]["worsening"].items():
            for key, a in arms.items():
                expected = sum(
                    n for k, n in a["histogram"].items() if float(k) >= float(cut)
                )
                assert obs[key] == [expected, a["assigned"] - a["missing"]]
            p, d = arms["placebo"], arms["drug"]
            possible = [
                (obs["drug"][0] + x) / d["assigned"]
                - (obs["placebo"][0] + z) / p["assigned"]
                for x, z in product(range(d["missing"] + 1), range(p["missing"] + 1))
            ]
            assert np.allclose([min(possible), max(possible)], obs["randomized_bounds"])
    assert not out["lev_ad"]["advance"]
    print(
        "Verified all withheld pairs, model readouts, crossover contrasts, 78-week thresholds and missingness bounds"
    )


if __name__ == "__main__":
    verify()

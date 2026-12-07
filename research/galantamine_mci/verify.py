"""Independent checks of score arithmetic, tipping points and censor-order bounds."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent


def common_or(tables):
    # Robins, Breslow and Greenland variance for a common log odds ratio.
    a, b, c, d = np.array(tables).T
    n = a + b + c + d
    r, s = a * d / n, b * c / n
    u, v = (a + d) / n, (b + c) / n
    R, S = r.sum(), s.sum()
    var = (
        (u * r).sum() / R**2 + (u * s + v * r).sum() / (R * S) + (v * s).sum() / S**2
    ) / 2
    return R / S, np.exp(
        np.log(R / S) + np.array([-1, 1]) * norm.ppf(0.975) * math.sqrt(var)
    )


def km(sequence):
    risk_set = len(sequence)
    survival = 1.0
    for value in sequence:
        if value == "event":
            survival *= (risk_set - 1) / risk_set
        risk_set -= 1
    return 1 - survival


def verify():
    ev = json.loads((ROOT / "evidence.json").read_text())
    scores = json.loads((ROOT / "results.json").read_text())
    forecasts = json.loads((ROOT / "forecasts.json").read_text())[
        "documented_conversion"
    ]
    studies = ev["mci"]
    assert [sum(r["analyzed"]) for r in studies] == [894, 1009]
    tables = []
    for r, summary in zip(studies, scores["studies"], strict=True):
        y, n = r["documented"], r["analyzed"]
        tables.append([y[0], n[0] - y[0], y[1], n[1] - y[1]])
        count = summary["additional_treated_events_to_erase_crude_benefit"]
        assert (y[0] + count - 1) * n[1] < y[1] * n[0] <= (y[0] + count) * n[1]
        for total, events, pct, censors in zip(
            n,
            y,
            r["published_percent"],
            summary["min_censored_before_final_event_if_same_risk_set"],
            strict=True,
        ):
            for number in (censors, censors - 1):
                sequence = ["censor"] * number + ["event"] * events
                sequence.extend(["censor"] * (total - len(sequence)))
                attained = round(100 * km(sequence), 1)
                assert attained == pct if number == censors else attained < pct
    # Exhaust every ordering for a small risk set, with censoring at study end allowed.
    for events in range(1, 6):
        for censored in range(7 - events):
            possible = []
            for t in itertools.combinations(range(events + censored), events):
                seq = [
                    "event" if j in t else "censor" for j in range(events + censored)
                ]
                possible.append(km(seq + ["censor"] * (7 - len(seq))))
            np.testing.assert_allclose(max(possible), events / (7 - censored))
    odds, interval = common_or(tables)
    np.testing.assert_allclose(
        [odds, *interval],
        [scores["count_meta"]["odds_ratio"], *scores["count_meta"]["interval"]],
    )
    first = scores["pooled_interval_tipping"]["events"]
    for extra in range(first + 1):
        for left in range(extra + 1):
            adjusted = np.array(tables)
            additions = np.array([left, extra - left])
            adjusted[:, 0] += additions
            adjusted[:, 1] -= additions
            assert (common_or(adjusted)[1][1] >= 1) == (extra == first)

    target = studies[1]
    obs = [
        np.r_[np.ones(y), np.zeros(n - y)]
        for y, n in zip(target["documented"], target["analyzed"], strict=True)
    ]
    observed = np.concatenate(obs)
    ceiling_prediction = np.concatenate([np.full(len(a), a.mean()) for a in obs])
    within = np.mean((observed - ceiling_prediction) ** 2)
    for method, pair in forecasts.items():
        pred = np.concatenate(
            [np.full(len(a), p) for a, p in zip(obs, pair, strict=True)]
        )
        s = scores["model_transfer"][method]
        np.testing.assert_allclose(s["target_brier"], np.mean((observed - pred) ** 2))
        np.testing.assert_allclose(
            s["target_brier"],
            within
            + s["brier_excess_from_overall_risk"]
            + s["brier_excess_from_contrast"],
        )
    print(
        "Verified source denominators, all arm contrasts, pooled sensitivity, censor bounds and participant-level Brier scores."
    )


if __name__ == "__main__":
    verify()

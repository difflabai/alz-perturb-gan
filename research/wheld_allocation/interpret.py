"""Check randomized contrasts, published follow-up denominators and nonresponse."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_offers import potentials, resamples
from measure import outcomes
from offer import BASE, PRIMARY
from wheld_data import HERE, save


def contrasts(d, write):
    dev = (
        d[d.block < 3].groupby(["arm", "home"]).documented.mean().groupby("arm").mean()
    )
    g = (
        d[d.block == 3]
        .groupby(["home", "arm"])
        .agg(documented=("documented", "mean"), unknown=("unknown", "mean"))
        .reset_index()
        .set_index("home")
    )
    w = (
        pd.read_csv(HERE / "home_offers.csv")
        .pivot(index="home", columns="method", values="offer")
        .loc[g.index]
    )
    a = g.arm.to_numpy()
    y = g.documented.to_numpy()
    m0, m1 = potentials(a, y, dev[0], dev[1])
    boot = resamples(a)
    rows = []
    for method, off in [
        ("all", np.ones(len(g))),
        ("none", np.zeros(len(g))),
        *((m, w[m].to_numpy()) for m in [*BASE, PRIMARY]),
    ]:
        diff = (off - w.lottery.to_numpy()) * (m1 - m0)
        lo, hi = np.quantile(diff[boot].mean(axis=1), [0.025, 0.975])
        rows.append(
            {
                "policy": method,
                "rate": np.mean(m0 + off * (m1 - m0)),
                "vs_lottery": diff.mean(),
                "lower": lo,
                "upper": hi,
            }
        )
    save(pd.DataFrame(rows), "lottery_comparisons.csv", write)
    # With fixed policy and adjustment, changing each unresolved outcome contributes
    # a signed linear term. Maximize/minimize it separately for each held home.
    rows = []
    for m in BASE:
        delta = w[PRIMARY].to_numpy() - w[m].to_numpy()
        obs = np.mean(delta * (m1 - m0))
        missing = 2 * delta * (2 * a - 1) * g.unknown.to_numpy()
        rows.append(
            {
                "comparator": m,
                "documented_contrast": obs,
                "unmeasured_worst": obs + np.minimum(missing, 0).mean(),
                "unmeasured_best": obs + np.maximum(missing, 0).mean(),
            }
        )
    save(pd.DataFrame(rows), "unmeasured_bounds.csv", write)


def interpret(cache, write):
    d = outcomes(cache)
    d["unknown"] = ~d.q_observed & ~d.died_no_followup
    contrasts(d, write)
    rows = []
    for arm, g in d.groupby("arm"):
        for name, keep in [
            ("all", g.arm.notna()),
            ("followup_flag", g.base_foll.eq(1)),
            ("followup_FAST", g.FAST_1.notna()),
        ]:
            s = g[keep]
            rows.append(
                {
                    "arm": arm,
                    "definition": name,
                    "people": len(s),
                    "paired_proxy": s.qchange.count(),
                    "paired_agitation": s.achange.count(),
                    "stage_at_followup_le4": (s.FAST_1 <= 4).sum(),
                    "stage_at_followup_5": (s.FAST_1 == 5).sum(),
                    "stage_at_followup_6": (s.FAST_1 == 6).sum(),
                    "stage_at_followup_7": (s.FAST_1 == 7).sum(),
                    "mean_proxy_change": s.qchange.mean(),
                    "mean_agitation_change": s.achange.mean(),
                }
            )
    save(pd.DataFrame(rows), "followup_definitions.csv", write)
    held = d[d.block == 3].copy()
    held["entry_stage"] = np.select(
        [held.FAST_0 <= 5, held.FAST_0 == 6], ["up_to_5", "6"], default="7"
    )
    bystage = held.groupby(["entry_stage", "arm"]).agg(
        people=("arm", "size"),
        homes=("home", "nunique"),
        paired_qol=("qchange", "count"),
        documented_maintenance=("documented", "sum"),
        mean_qol_change=("qchange", "mean"),
        paired_agitation=("achange", "count"),
        both_gains=("both_gains", "sum"),
        death_without_followup=("died_no_followup", "sum"),
    )
    save(bystage.reset_index(), "baseline_stage.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    interpret(a.cache, a.write)

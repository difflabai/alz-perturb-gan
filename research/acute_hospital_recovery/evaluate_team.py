"""Score frozen opposite-ward priorities and measure recovery and missing outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from forecast_team import PRIMARY, SIMPLE
from scipy.stats import binomtest
from team_data import ARMS, HERE, load, table


def clinical(d, write):
    totals, shortcuts, audit = [], [], []
    effects = []
    rng = np.random.default_rng(171227)
    for arm in ARMS:
        group = d.loc[d.arm == arm]
        alive = group.alive
        admitted_help = group.pi_trans_b.lt(3)
        tran = group.po_trans_b
        assert tran[~alive].isna().all()
        for name, select in [
            ("all", group.age.notna()),
            ("assistance_at_admission", admitted_help),
            ("independent_at_admission", ~admitted_help),
        ]:
            s = group[select]
            totals.append(
                {
                    "ward": arm,
                    "group": name,
                    "participants": len(s),
                    "died": (~s.alive).sum(),
                    "alive_missing_transfer": (s.alive & s.po_trans_b.isna()).sum(),
                    "transfer_help": s.po_trans_b.lt(3).sum(),
                    "independent": s.po_trans_b.eq(3).sum(),
                    "independently_walking": (s.alive & s.po_mob_b.eq(3)).sum(),
                    "alive_missing_walking": (s.alive & s.po_mob_b.isna()).sum(),
                }
            )
        strata = []
        for residence in [0, 1]:
            sub = group[group.pi_residencecode == residence]
            weights = d.pi_residencecode.eq(residence).mean()
            measured_success = sub.po_trans_b.eq(3).to_numpy()
            missing = (sub.alive & sub.po_trans_b.isna()).to_numpy()
            ix = rng.integers(len(sub), size=(5000, len(sub)))
            strata.append(
                weights
                * np.r_[
                    measured_success.mean(),
                    missing.mean(),
                    measured_success[ix].mean(axis=1),
                ]
            )
        effects.append(np.sum(strata, axis=0))
        paired = group.mmse_gain.notna()
        for cutoff in [2, 3, 5]:
            gain = group.mmse_gain.ge(cutoff)
            for label, select in [
                ("improved", gain),
                ("improved_initial_help", gain & admitted_help),
                ("improved_initial_independent", gain & ~admitted_help),
                ("smaller_gain", paired & ~gain),
                ("no_paired_cognition", ~paired),
            ]:
                s = group[alive & select]
                n = s.po_trans_b.notna().sum()
                cases = s.po_trans_b.lt(3).sum()
                ci = (
                    binomtest(cases, n).proportion_ci(method="wilson")
                    if n
                    else (np.nan, np.nan)
                )
                shortcuts.append(
                    {
                        "ward": arm,
                        "mmse_threshold": cutoff,
                        "group": label,
                        "alive": len(s),
                        "measured_transfer": n,
                        "help": cases,
                        "independent": n - cases,
                        "missing_transfer": len(s) - n,
                        "measured_help_lo": ci[0],
                        "measured_help_hi": ci[1],
                    }
                )
        fields = [
            f"po_{item}_b"
            for item in [
                "feed",
                "groom",
                "dress",
                "bath",
                "toilet",
                "bladd",
                "bowel",
                "trans",
                "mob",
                "stair",
            ]
        ]
        barthel = group[fields].sum(axis=1, min_count=10)
        comparable = group.po_mmse_total.notna() & group.followup_sum.notna()
        audit.append(
            {
                "ward": arm,
                "released": len(group),
                "alive": alive.sum(),
                "initial_mmse": group.admission_mmse.count(),
                "followup_raw_total_present": group.po_mmse_total.count(),
                "followup_mmse_among_survivors": group.loc[
                    alive, "po_mmse_total"
                ].count(),
                "zero_total_after_death": group.loc[~alive, "po_mmse_total"]
                .eq(0)
                .sum(),
                "followup_complete_items": group.followup_sum.count(),
                "item_total_disagreements": (
                    group.po_mmse_total[comparable] != group.followup_sum[comparable]
                ).sum(),
                "total_without_complete_items": (
                    group.po_mmse_total.notna() & group.followup_sum.isna()
                ).sum(),
                "complete_items_without_total": (
                    group.followup_sum.notna() & group.po_mmse_total.isna()
                ).sum(),
                "paired_mmse": (alive & paired).sum(),
                "improved": (alive & group.mmse_gain.ge(3)).sum(),
                "complete_barthel": barthel.count(),
                "mean_barthel": barthel.mean(),
            }
        )
    usual, specialist = effects
    delta = specialist - usual
    lo, hi = np.quantile(delta[2:], [0.025, 0.975])
    table(pd.DataFrame(totals), "ward_outcomes.csv", write)
    table(pd.DataFrame(shortcuts), "cognition_and_assistance.csv", write)
    table(pd.DataFrame(audit), "source_audit.csv", write)
    table(
        pd.DataFrame(
            [
                {
                    "usual": usual[0],
                    "specialist": specialist[0],
                    "difference": delta[0],
                    "bootstrap_low": lo,
                    "bootstrap_high": hi,
                    "missing_bound_low": delta[0] - usual[1],
                    "missing_bound_high": delta[0] + specialist[1],
                }
            ]
        ),
        "ward_difference.csv",
        write,
    )


def capacity_bootstrap(scores, observed, indices, k):
    # Reallocate the same number of appointments in each resampled ward cohort.
    out = []
    for ix in np.array_split(indices, 25):
        values = np.round(scores[ix], 12)
        cut = np.partition(values, -k, axis=1)[:, -k, None]
        above, at = values > cut, values == cut
        fraction = (k - above.sum(axis=1)) / at.sum(axis=1)
        out.extend(
            (above * observed[ix]).sum(axis=1)
            + fraction * (at * observed[ix]).sum(axis=1)
        )
    return np.array(out)


def score(d, write):
    f = pd.read_csv(HERE / "forecasts.csv", float_precision="round_trip")
    rows, boot, gains = [], {}, {}
    rng = np.random.default_rng(693401)
    for arm in ARMS:
        ward = f[f.ward == arm]
        people = ward.study_number.unique()
        held = d.loc[people]
        assert held.arm.eq(arm).all() and held.alive.all()
        y = held.po_trans_b.lt(3).to_numpy()
        unknown = held.po_trans_b.isna().to_numpy()
        n = len(held)
        k = n // 2
        indices = rng.integers(n, size=(5000, n))
        for method, result in ward.groupby("method", sort=False):
            result = result.set_index("study_number").loc[people]
            w = result.priority.to_numpy()
            assert np.isclose(w.sum(), k)
            hits = w @ y
            rows.append(
                {
                    "ward": arm,
                    "method": method,
                    "participants": n,
                    "slots": k,
                    "measured": (~unknown).sum(),
                    "needs_help": y.sum(),
                    "reached": hits,
                    "deferred": y.sum() - hits,
                    "sensitivity": hits / y.sum(),
                    "unknown_selected": w @ unknown,
                }
            )
            gains[method] = gains.get(method, 0) + hits
            b = capacity_bootstrap(result.score.to_numpy(), y, indices, k)
            boot[method] = boot.get(method, 0) + b
    pairs = []
    for comparator in SIMPLE:
        lo, hi = np.quantile(boot[PRIMARY] - boot[comparator], [0.025, 0.975])
        pairs.append(
            {
                "comparator": comparator,
                "primary_reached": gains[PRIMARY],
                "comparator_reached": gains[comparator],
                "difference": gains[PRIMARY] - gains[comparator],
                "lower": lo,
                "upper": hi,
            }
        )
    table(pd.DataFrame(rows), "priority_results.csv", write)
    table(pd.DataFrame(pairs), "priority_comparisons.csv", write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = load(args.cache)
    clinical(data, args.write)
    score(data, args.write)

"""Second calculation from the frozen public inputs with scipy, statsmodels and pandas."""

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep

BASE = Path(__file__).resolve().parent
SRC = BASE / "extension" / "direct"


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-9)


def events():
    a = pd.read_csv(SRC / "risks.csv")
    b = pd.read_csv(SRC / "uk_rates.csv")
    raw = pd.read_table(SRC / "events.tsv")
    pd.testing.assert_frame_equal(a[raw.columns], raw)
    tally = pd.read_table(SRC / "uk_flow.tsv", index_col="outcome")[["g", "d"]]
    n = tally.sum()
    stop = n - tally.loc["completed"]
    tally.loc["incomplete"] = stop
    tally.loc["nonfatal_exit"] = stop - tally.loc["deaths"]
    tally.loc["ae_or_death"] = tally.loc["stopped_ae"] + tally.loc["deaths"]
    equal(b[["treated", "control"]].to_numpy(), tally.loc[b.outcome].to_numpy())
    equal(b.n_treated, n.g)
    equal(b.n_control, n.d)
    all_rows = pd.concat([a, b])
    equal(len(all_rows), 49)
    for r in all_rows.itertuples():
        x, y = int(r.treated), int(r.control)
        m, k = int(r.n_treated), int(r.n_control)
        limits = confint_proportions_2indep(
            x, m, y, k, method="newcomb", compare="diff"
        )
        equal(
            [r.difference_pp, r.low_pp, r.high_pp],
            100 * np.array([x / m - y / k, *limits]),
        )
    raw_p = [
        stats.fisher_exact(
            [[r.treated, r.n_treated - r.treated], [r.control, r.n_control - r.control]]
        ).pvalue
        for r in a.itertuples()
    ]
    equal(raw_p, a.fisher)
    equal(multipletests(raw_p, method="holm")[1], a.holm)
    return len(all_rows)


def scores():
    source = pd.read_table(
        SRC / "function.tsv", index_col=["trial", "measure", "visit"]
    )
    rows = pd.read_csv(SRC / "contrasts.csv")
    equal(len(rows), 12)
    for r in rows.itertuples():
        now = source.loc[(r.trial, r.measure, r.visit)]
        entry = (r.trial, r.measure, "entry")
        change = now.g - now.d
        if entry in source.index:
            before = source.loc[entry]
            change = (now.g - before.g) - (now.d - before.d)
        equal(r.raw_change_g_minus_d, change)
        equal(r.oriented_change, change * now.direction)
        equal(r.change_per_100, change * now.direction * 100 / now.scale_max)
        if r.interval_for == "unknown":
            if np.isfinite([r.estimate, r.se, r.low, r.high]).any():
                raise ValueError("Unexpected uncertainty")
            continue
        mu = now.direction * (now.g - now.d)
        s = np.array([now.g_spread, now.d_spread])
        if now.type != "change_se":
            s /= np.sqrt([now.n_g, now.n_d])
        sd = np.linalg.norm(s)
        equal(
            [r.estimate, r.se, r.low, r.high],
            [mu, sd, *stats.norm.interval(0.95, loc=mu, scale=sd)],
        )
    uk = source.loc["uk", "Bristol", "52 weeks"]
    for q in pd.read_csv(SRC / "bristol.csv").itertuples():
        sig = np.array([-uk.g_spread, uk.d_spread])
        sd = np.sqrt(sig @ np.array([[1, q.correlation], [q.correlation, 1]]) @ sig)
        val = [uk.d - uk.g, sd, *stats.norm.interval(0.95, loc=uk.d - uk.g, scale=sd)]
        equal([q.estimate, q.se, q.low, q.high], val)
        equal(
            [q.estimate_per100, q.se_per100, q.low_per100, q.high_per100],
            np.array(val) / 0.60,
        )
    for q in pd.read_csv(SRC / "uk_sensitivity.csv").itertuples():
        expected = (uk.d - uk.g) + (
            1 if q.arm_losing_more == "d" else -1
        ) * q.required_extra_loss_per_exit * q.nonfatal_exits / q.arm_n
        equal(q.target_contrast, expected)
    a = source.loc["japan", "FAQ", "entry"]
    b = source.loc["japan", "FAQ", "12 months"]
    g = b.g - a.g
    d = b.d - a.d

    def paired_sd(first, last, r):
        v = np.array([first, -last])
        return np.sqrt(v @ np.array([[1, r], [r, 1]]) @ v / 19)

    cutoff = optimize.brentq(
        lambda z: stats.t.sf(g / paired_sd(a.g_spread, b.g_spread, z), 18) * 2 - 0.01,
        0,
        0.999,
    )
    for q in pd.read_csv(SRC / "paired.csv").itertuples():
        equal(q.minimum_rho_g_for_reported_p, cutoff)
        s = paired_sd(a.g_spread, b.g_spread, q.rho_g)
        t = paired_sd(a.d_spread, b.d_spread, q.rho_d)
        equal(q.consistent_with_g_p, int(2 * stats.t.sf(g / s, 18) < 0.01))
        sd = np.hypot(s, t)
        equal(
            [q.estimate, q.se, q.low, q.high],
            [d - g, sd, *stats.norm.interval(0.95, loc=d - g, scale=sd)],
        )
        equal(
            [q.low_df18, q.high_df18], stats.t.interval(0.95, 18, loc=d - g, scale=sd)
        )
    for q in pd.read_csv(SRC / "missing.csv").itertuples():
        equal(np.mean([d - g] * 19 + [q.required_gap_among_missing] * 6), q.threshold)
        equal(np.mean([d - g] * 19 + [0] * 6), q.if_no_difference_among_missing)


def adherence():
    scenarios = 0
    for q in pd.read_csv(SRC / "cost.csv").itertuples():
        # Subtract the unknown outcomes in each group, then put every possible count back.
        g = (23 - q.regained + np.arange(13))[:, None] / 66
        d = (18 + np.arange(9))[None, :] / 67
        risks = 100 * (g - d)
        equal(
            [
                q.minimum_pp,
                q.maximum_pp,
                q.all_missing_counted_nonadherent,
                q.assessed_only,
            ],
            [
                risks.min(),
                risks.max(),
                risks[-1, -1],
                100 * ((23 - q.regained) / 54 - 18 / 59),
            ],
        )
        scenarios += risks.size
    equal(scenarios, 1170)
    return scenarios


def pricing(source):
    products = pd.read_csv(
        SRC / "presentations.csv", dtype={"presentation_code": str}
    ).set_index("presentation_code")
    if source:
        cols = [
            "GENERIC_BNF_EQUIVALENT_CODE",
            "BNF_PRESENTATION_CODE",
            "ITEMS",
            "TOTAL_QUANTITY",
            "NIC",
        ]
        sums = cols[-3:]
        generics = (
            pd.read_csv(BASE / "tables/england.csv", dtype=str)
            .set_index("id")
            .loc[products.id, "bnf_code"]
        )
        pieces = []
        for chunk in pd.read_csv(
            source / "pca.csv",
            usecols=cols,
            encoding="latin1",
            dtype={k: str for k in cols[:2]},
            chunksize=75000,
        ):
            pieces.append(chunk.loc[chunk[cols[0]].isin(generics)])
        totals = pd.concat(pieces).groupby(cols[1])[sums].sum()
        if set(totals.index) != set(products.index):
            raise ValueError("Check dispensing codes")
        equal(
            totals.loc[products.index].to_numpy(),
            products[["items", "quantity", "nic_gbp"]].to_numpy(),
        )
    rates = pd.read_csv(BASE / "tables/us.csv", dtype=str).set_index("id")
    for frame in [products, pd.read_csv(SRC / "prices.csv")]:
        for r in frame.itertuples():
            if hasattr(r, "market") and r.market == "US":
                rate = Decimal(rates.loc[r.id, "usd"])
            else:
                p = (
                    products.loc[products.id == r.id]
                    if hasattr(r, "market")
                    else products.loc[[r.Index]]
                )
                rate = sum(Decimal(str(a)) for a in p.nic_gbp) / int(p.quantity.sum())
            units = 2 if r.id == "galantamine" else 1
            equal(
                [r.days_28, r.weeks_24],
                [
                    float(
                        (rate * days * units).quantize(
                            Decimal("0.01"), rounding=ROUND_HALF_UP
                        )
                    )
                    for days in (28, 168)
                ],
            )
    return len(products)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        help="Recount English dispensing from the original PCA file",
    )
    args = p.parse_args()
    scores()
    print(
        events(),
        "risk rows,",
        adherence(),
        "adherence scenarios,",
        pricing(args.source),
        "English presentations and continuous results independently verified.",
    )

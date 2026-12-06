"""Explore effect modification and a recorded functional event at the baseline split."""

import numpy as np
import pandas as pd
from scipy.stats import t

from learn import ARMS, DESIGN, ROOT, cohort, split
from patient_events import risk_difference
from trial import DESIGN as SOURCE


def evaluate(data, label, cut, supported, effects, events):
    comparator, active = ARMS
    data = data.assign(change=data.after - data.before)
    stats = data.groupby(["arm", "band"]).change.agg(["count", "mean", "var"])
    strata = pd.MultiIndex.from_product([ARMS, ["lower", "higher"]])
    stats = stats.reindex(strata)
    # Lower-minus-higher difference in the treatment minus comparator contrasts.
    effect = (
        -stats.loc[(comparator, "lower"), "mean"]
        + stats.loc[(comparator, "higher"), "mean"]
        + stats.loc[(active, "lower"), "mean"]
        - stats.loc[(active, "higher"), "mean"]
    )
    low = high = np.nan
    if supported and stats["count"].fillna(0).min() >= 2:
        terms = stats["var"] / stats["count"]
        se = np.sqrt(terms.sum())
        margin = 0
        if se:
            df = se**4 / (terms**2 / (stats["count"] - 1)).sum()
            margin = t.ppf(0.975, df) * se
        low, high = effect - margin, effect + margin
    effects.append(
        dict(
            fold=label,
            n=len(data),
            oriented_cut=cut,
            training_support=supported,
            lower_minus_higher_contrast=effect if supported else np.nan,
            lower95=low,
            upper95=high,
        )
    )
    spec = SOURCE["events"][DESIGN["functional_event"]]
    met = pd.Series(True, index=data.index)
    for term in spec["all"]:
        value = data[term["column"]]
        if "subtract" in term:
            value = value - data[term["subtract"]]
        met &= {"eq": value.eq, "ge": value.ge, "gt": value.gt}[term["op"]](
            term["threshold"]
        )
    for band in ("lower", "higher"):
        a = met[(data.arm == active) & (data.band == band)]
        c = met[(data.arm == comparator) & (data.band == band)]
        lo, diff, hi = (
            100 * risk_difference(a.sum(), len(a), c.sum(), len(c))
            if len(a) and len(c)
            else (np.nan, np.nan, np.nan)
        )
        events.append(
            dict(
                fold=label,
                band=band,
                oriented_cut=cut,
                endpoint=spec["outcome"],
                active_events=int(a.sum()),
                active_n=len(a),
                comparator_events=int(c.sum()),
                comparator_n=len(c),
                difference_per100=diff,
                lower95=lo,
                upper95=hi,
            )
        )


def main():
    data = cohort()
    cuts, support, effects, events, held = [], [], [], [], []
    for fold in (0, 1):
        _, test, cut, supported = split(data, fold)
        cuts.append(cut)
        support.append(supported)
        held.append(test)
        evaluate(test, fold, cut, supported, effects, events)
    if cuts[0] == cuts[1] and all(support):
        evaluate(pd.concat(held), "both", cuts[0], True, effects, events)
    for name, rows in [("interactions", effects), ("functional_events", events)]:
        pd.DataFrame(rows).to_csv(
            ROOT / (name + ".csv"), index=False, float_format="%.12g"
        )


if __name__ == "__main__":
    main()

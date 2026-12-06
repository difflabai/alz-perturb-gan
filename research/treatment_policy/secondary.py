"""Assess the frozen choices on an additional functional or symptom outcome."""

import numpy as np
import pandas as pd

from evaluate import ROOT, interval, write
from split_trial import ARMS, GROUPS, cutpoint, split_people


def main():
    people = split_people()
    primary = pd.read_csv(ROOT / "policy_values.csv")
    result, support = [], []
    for half in (0, 1):
        cut = cutpoint(people.loc[people.half == half])
        test = people.loc[people.half != half].copy()
        test["subgroup"] = np.where(test.baseline.gt(cut), "upper", "lower")
        available = test.secondary.notna()
        if (
            not test.loc[available, "secondary"]
            .between(
                test.loc[available, "allowed_low"], test.loc[available, "allowed_high"]
            )
            .all()
        ):
            raise ValueError("Outcome outside the scale's permitted values")
        test["completed_low"] = test.secondary.fillna(test.allowed_low)
        test["completed_high"] = test.secondary.fillna(test.allowed_high)
        index = pd.MultiIndex.from_product([GROUPS, ARMS], names=["subgroup", "arm"])
        groups = (
            test.groupby(["subgroup", "arm"])
            .agg(
                total=("secondary", "size"),
                measured=("secondary", "count"),
                mean=("secondary", "mean"),
                low=("completed_low", "mean"),
                high=("completed_high", "mean"),
            )
            .reindex(index)
        )
        support.append(groups.reset_index().assign(half_trained=half))
        rates, lo, hi = (
            groups[col].to_numpy().reshape(2, 2) for col in ("mean", "low", "high")
        )
        weights = groups.total.to_numpy().reshape(2, 2).sum(axis=1) / len(test)
        for row in primary[
            (primary.half_trained == half) & (primary.estimand == "response")
        ].itertuples():
            options = [ARMS.index(row.lower_action), ARMS.index(row.upper_action)]
            selected = np.eye(2)[options]
            for target in ("response", *ARMS):
                ref = 0 if target == "response" else np.eye(2)[ARMS.index(target)]
                coeff = weights[:, None] * (selected - ref)
                nonzero = coeff != 0
                score = float(np.sum(coeff[nonzero] * rates[nonzero]))
                lower, upper = interval(coeff, lo, hi)
                result.append(
                    dict(
                        half_trained=half,
                        method=row.method,
                        threshold=row.threshold,
                        estimand=target,
                        available_case=score,
                        missing_low=lower,
                        missing_high=upper,
                    )
                )
    write(pd.concat(support, ignore_index=True), "secondary_counts.csv")
    write(pd.DataFrame(result), "secondary_values.csv")


if __name__ == "__main__":
    main()

"""Link cognitive improvement, maintained function and skin symptoms within patients."""

import sys

import pandas as pd
from common import ROOT, overlap, participants, write
from known import priority_scores
from scipy.stats import binomtest

sys.path.insert(0, str(ROOT.parent))
from clinical_decision_transfer.clinical import difference

SHA = "dd2c7501360c0c471473524c605b95bfbc8b4670cc0d9e46489a07e568b05e4c"


def main():
    d = participants()
    d["gain"] = d.cog_change.le(-4)
    d["with_adl"] = d.gain & d.adl_change.ge(0)
    d["success"] = d.with_adl & ~d.itch_or_rash
    d["event"] = ~d.success
    results = []
    for name, part, enrolled in [
        ("all", d, 300),
        ("minimal WMH", d[d.wmh == 0], 206),
        ("moderate WMH", d[d.wmh == 1], 94),
    ]:
        for endpoint in ["gain", "with_adl", "success"]:
            n = len(part)
            responders = int(part[endpoint].sum())
            ci = binomtest(responders, n).proportion_ci(method="wilson")
            results.append(
                {
                    "group": name,
                    "endpoint": endpoint,
                    "enrolled": enrolled,
                    "assessed": n,
                    "responders": responders,
                    "assessed_rate": responders / n,
                    "assessed_lower": ci.low,
                    "assessed_upper": ci.high,
                    "enrolled_min": responders / enrolled,
                    "enrolled_max": (responders + enrolled - n) / enrolled,
                }
            )
    write("recovery", results)
    write("priority", priority_scores(d, SHA))
    source = pd.read_csv(ROOT / "ideal.csv")
    out = []
    for population, group in source.groupby("population", sort=False):
        arms = group.set_index("arm")
        rates = (
            arms.rate_percent / 100
            if arms.responders.isna().all()
            else arms.responders / arms.rated
        )
        for first, second in [
            ("patch", "placebo"),
            ("capsule", "placebo"),
            ("patch", "capsule"),
        ]:
            ci = (None, None)
            if arms.responders.notna().all():
                left, right = arms.loc[first], arms.loc[second]
                _, *ci = difference(
                    int(left.responders),
                    int(left.rated),
                    int(right.responders),
                    int(right.rated),
                )
            out.append(
                {
                    "population": population,
                    "first": first,
                    "second": second,
                    "first_rate": rates[first],
                    "second_rate": rates[second],
                    "difference": rates[first] - rates[second],
                    "lower": ci[0],
                    "upper": ci[1],
                }
            )
    write("randomized", out)

    overlap(d, SHA)


if __name__ == "__main__":
    main()

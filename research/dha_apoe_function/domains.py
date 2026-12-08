"""Clinical margins from reported arm intervals, with explicit covariance assumptions."""

import argparse
from collections import defaultdict

from source import read, save


def domains():
    grouped = defaultdict(dict)
    for r in read("prevent_outcomes.csv"):
        grouped[r["outcome"], r["group"]][r["arm"]] = r
    out = []
    for (outcome, group), arms in grouped.items():
        a, p = (arms[k] for k in ("dha", "placebo"))
        diff = float(a["mean"]) - float(p["mean"])
        # Outer Wald bounds for a single difference, allowing any covariance.
        # Reported marginal limits have been rounded; these are approximate.
        low = float(a["low"]) - float(p["high"])
        hi = float(a["high"]) - float(p["low"])
        out.append(
            {
                "outcome": outcome,
                "group": group,
                "dha_minus_placebo": diff,
                "marginal_lower": low,
                "marginal_upper": hi,
                "n_any_visit_dha": a["n_any_visit"],
                "n_any_visit_placebo": p["n_any_visit"],
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    save("domain_contrasts.csv", domains(), p.parse_args().write)

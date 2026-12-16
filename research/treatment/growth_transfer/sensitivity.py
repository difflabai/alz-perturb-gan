"""Secondary contrasts after the main evaluation. No model selection or substitutions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from assess_transfer import intervals, observations, scoring, unmask
from locked import verify_freeze
from results_io import KEY, join, output, read


def controls(check):
    raw = read(Path("sanger_results.csv.gz"))
    base = raw[raw.n.ge(100) & raw.role.eq("listed")]
    use = join(base, read(Path("prism_features.csv.gz")))
    use["warning"] = use.ptc.lt(80).astype(int)
    use["within"] = np.maximum(use.level, use.prism_level).le(
        use.key.map(read(Path("blood.csv")).set_index("key").peak)
    )
    keep = [
        *KEY,
        "name",
        "identity",
        "series",
        "ASSAY",
        "DURATION",
        "DRUG_ID",
        "control",
        "median",
        "ptc",
        "n",
        "A549",
        "THP1",
        "warning",
        "within",
    ]
    output("other_controls.csv", use[keep].sort_values(KEY), check)
    k = ["key", "level", "prism_level", "DRUG_ID", "series", "ASSAY", "DURATION"]
    s = use[use.control.eq("NC-1") & use.identity.eq("exact")]
    if set(map(tuple, s[KEY].values)) != set(
        map(tuple, read(Path("sanger.csv"))[KEY].values)
    ):
        raise ValueError("Panel moved")
    diff = s[k + ["name", "warning", "ptc"]].merge(
        use[use.control.eq("NC-0") & use.identity.eq("exact")][k + ["warning", "ptc"]],
        on=k,
        validate="1:1",
        suffixes=("_solvent", "_untreated"),
        how="left",
    )
    output("paired_controls.csv", diff.sort_values(k), check)
    print(
        use.groupby(["series", "control", "identity"]).agg(
            drugs=("key", "nunique"), rows=("key", "count"), warnings=("warning", "sum")
        )
    )
    print(pd.crosstab(diff.warning_solvent, diff.warning_untreated))


def closer(check):
    z = read(Path("predictions_100.csv.gz"))
    t = unmask(z, observations(), read(Path("blood.csv")))
    t["distance"] = np.maximum(t.level / t.prism_level, t.prism_level / t.level)
    methods = [
        "Median",
        "Distribution",
        "Curve",
        "CellGemma measured",
        "CellGemma generated",
        "Uniform",
        "Stack without generated",
        "ParticleGAN repeat",
    ]
    rows = []
    pairs = []
    for source, d in t.groupby("test"):
        for limit in [1.1, 1.25, 1.5, 2]:
            for scope in ["all", "within"]:
                sub = d[d.distance.le(limit)]
                if scope == "within":
                    sub = sub[sub.within]
                if sub.key.nunique() < 10 or sub.warning.sum() == 0:
                    print(
                        "No comparison",
                        source,
                        limit,
                        scope,
                        len(sub),
                        sub.key.nunique(),
                        sub.warning.sum(),
                    )
                    continue
                metrics, _ = scoring(sub, methods, 100, scope)
                rows.extend({"max_fold": limit, **o} for o in metrics)
                pairs.extend(
                    {"max_fold": limit, **o}
                    for o in intervals(sub, scope)
                    if o["method"] in methods and o["comparison"] in methods
                )
    output("nearby.csv", pd.DataFrame(rows), check)
    output("nearby_intervals.csv", pd.DataFrame(pairs), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    verify_freeze()
    controls(args.check)
    closer(args.check)

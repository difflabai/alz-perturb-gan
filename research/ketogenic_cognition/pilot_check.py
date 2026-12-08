"""Check reconstructed visit means and document completion for every enrollee."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from crossover import article
from diet import HERE, table


def audit(cache, write):
    root = article(
        cache,
        "PMC6021549",
        "bdd4c78bbbf13ef807746b956e75a2572180b85cbc03cf6a87e0ce5d35f1716a",
    )
    participants = []
    for row in root.find(".//table-wrap[@id='tbl1']").findall(".//tr"):
        s = [" ".join("".join(c.itertext()).split()) for c in row]
        if len(s) == 6 and s[0][:2].isdigit():
            participants.append([int(s[0][:2]), float(s[1]), s[3] == "X", s[4], s[5]])
    d = pd.DataFrame(
        participants, columns=["subject", "cdr", "completed", "withdrawal", "symptoms"]
    )
    assert len(d) == 15 and d.subject.is_unique
    table(d, "disposition.csv", write)
    published = {}
    for row in root.find(".//table-wrap[@id='tbl3']").findall(".//tr"):
        cells = [" ".join("".join(c.itertext()).split()) for c in row]
        if cells[0] == "ADAS-cog":
            for key, value in zip(
                [
                    (group, v)
                    for group in ("all", "stable_medication")
                    for v in ("baseline", "month3", "washout")
                ],
                cells[1:],
                strict=True,
            ):
                published[key] = list(map(float, re.findall(r"\d+\.\d+", value)[:2]))
    f = pd.read_csv(HERE / "trajectories.csv")
    checks = []
    for link, rows in f.groupby("linkage"):
        assert set(rows.subject) == set(d.loc[d.completed, "subject"])
        for (group, visit), (mean, sd) in published.items():
            selected = (
                rows[rows.subject.ne(5)] if group == "stable_medication" else rows
            )
            vals = selected[visit].dropna()
            checks.append(
                [link, group, visit, len(vals), vals.mean(), mean, vals.std(), sd]
            )
            np.testing.assert_allclose(
                [vals.mean(), vals.std()], [mean, sd], atol=0.051
            )
    table(
        pd.DataFrame(
            checks,
            columns=[
                "linkage",
                "population",
                "visit",
                "observed",
                "reconstructed_mean",
                "reported_mean",
                "reconstructed_sd",
                "reported_sd",
            ],
        ),
        "visit_checks.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    audit(a.cache, a.write)

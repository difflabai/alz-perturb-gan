"""Post-hoc checks of missing answers and secondary outcomes, keeping every pick in place."""

import argparse
from pathlib import Path

import pandas as pd

from everyday_collect import gather, study
from everyday_read import newcombe
from everyday_screen import OUT, D, read, save

REV = {"NCT02459080": (212, 209, 209, 0.8045), "NCT02512510": (205, 209, 208, 0.7346)}
REVIEW = "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2018/210598Orig1s000StatR.pdf#page=28"


def delta(a, b, n, m):
    if not (0 <= a <= n and 0 <= b <= m and min(n, m) > 0):
        raise ValueError("Invalid responders")
    return 100 * (a / n - b / m)


def missing(a, b, n, m, started, placebo):
    if not 0 < n <= started or not 0 < m <= placebo:
        raise ValueError("Wrong flow")
    lo, hi = newcombe(a, b, n, m)
    return {
        "treated": a,
        "controls": b,
        "assessed": n,
        "compared": m,
        "started": started,
        "placebo": placebo,
        "missing_active": started - n,
        "missing_control": placebo - m,
        "assessed_gap": delta(a, b, n, m),
        "lower": lo,
        "upper": hi,
        "none_respond": delta(a, b, started, placebo),
        "worst": delta(a, b + placebo - m, started, placebo),
        "best": delta(a + started - n, b, started, placebo),
    }


def attrition(cache, t):
    out = []
    for key, (started, placebo, table_placebo, adjusted) in REV.items():
        row = t.loc[key]
        z = study(cache, key)["resultsSection"]["participantFlowModule"]
        milestone = z["periods"][0]["milestones"][0]
        labels = {v["id"]: v["title"] for v in z["groups"]}
        counts = {
            labels[v["groupId"]]: int(v["numSubjects"])
            for v in milestone["achievements"]
        }
        if (
            milestone["type"] != "STARTED"
            or row.drug != "revefenacin"
            or (row.active, row.control, row.unit)
            != ("TD-4208-1", "Placebo", "respond_n")
            or (counts[row.active], counts[row.control]) != (started, placebo)
        ):
            raise ValueError("Wrong comparison")
        a, b, n, m = map(
            int, [row.active_value, row.control_value, row.active_n, row.control_n]
        )
        out.append(
            dict(
                trial=key,
                **missing(a, b, n, m, started, placebo),
                summary_table_placebo=table_placebo,
                adjusted_p=adjusted,
                source=REVIEW,
            )
        )
    return pd.DataFrame(out)


def run(cache, check):
    gather(cache, False, True)
    t = read(OUT / "results.csv").set_index("trial", verify_integrity=True)
    ranks = read(OUT / "ranks.csv")
    if D == "copd":
        save("missing_responses.csv", attrition(cache, t), check)
    rows = []
    for (panel, rule), group in ranks[ranks.picked].groupby(["panel", "method"]):
        x = t.loc[group.trial]
        if not x.selected.all() or not x.index.is_unique:
            raise ValueError("Missing choice")
        hits = x.outcome.eq("pass")
        main = x.result_type.eq("PRIMARY")
        supplied = x.test_source.eq("registry")
        rows.append(
            {
                "panel": panel,
                "method": rule,
                "picked": len(x),
                "unresolved": x.outcome.eq("unknown").sum(),
                "with_primary": main.sum(),
                "assessable_primary": (main & x.outcome.ne("unknown")).sum(),
                "nominal": hits.sum(),
                "registry_only": (hits & supplied).sum(),
                "primary_only": (hits & main).sum(),
                "larger_primary": (hits & main & x.larger.eq("yes")).sum(),
                "removing_rev_nominal": (hits & ~x.index.isin(REV)).sum(),
            }
        )
    save("sensitivity.csv", pd.DataFrame(rows), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.cache, a.check)

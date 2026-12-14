"""Replay a human review of the protocol-selected results. Pin tests to their arms."""

import os
import sys
from decimal import Decimal
from pathlib import Path

import pandas as pd

# The shared trial reader and model audit live in the COPD checkout.
sys.path.insert(
    1, str(Path(os.environ["LUNG"]).resolve() / "research/treatment/trial_effects")
)
from collect import local, selected_rows, snapshots
from registry import PROJECTS, save, therapy
from verdict import decision

HERE = Path(__file__).resolve().parent
RILA = "NCT01428453"
BAYES = "NCT00430300"
ONE_SIDED = "NCT00930059"


def specs():
    a = {}
    for ln in (HERE / "review.txt").read_text().splitlines():
        if not ln or ln.startswith("#"):
            continue
        n, groups, sel, kind, expected, note = ln.split("|")
        n = "NCT" + n
        if (
            len(groups) != 2
            or len(set(groups)) != 2
            or n in a
            or kind not in {"R", "D"}
        ):
            raise ValueError("Review key")
        a[n] = (groups, sel, kind, expected, note)
    return a


def get(rows, tag, key):
    items = {r[tag]: r for r in rows}
    if len(items) != len(rows) or key not in items:
        raise ValueError("Group ambiguity")
    return items[key]


def arms(code, groups):
    return [code + f"{int(i):03}" for i in groups]


def summary(m, n, groups, expected):
    items = m["classes"]
    sec = items[1 if n in [BAYES, "NCT03828747"] else 0]
    if len(sec["categories"]) != 1:
        raise ValueError(n + " categories")
    cat = sec["categories"][0]
    den = cat.get("denoms", sec.get("denoms", m["denoms"]))
    if len(den) != 1:
        raise ValueError(n + " denominators")
    keys = arms("OG", groups)
    values = [get(cat["measurements"], "groupId", k)["value"] for k in keys]
    nums = [int(get(den[0]["counts"], "groupId", k)["value"]) for k in keys]
    if [Decimal(x) for x in expected.split("/")] != [Decimal(x) for x in values]:
        raise ValueError(n + " mismatched arm values " + str(values))
    if n == BAYES:
        # This arm-specific visit count is in the class label, not denoms.
        if "14, 17, 29, 15" not in sec["title"]:
            raise ValueError("Visit count")
        nums = [29, 15]
    return {
        "groups": "|".join(keys),
        "active_value": values[0],
        "placebo_value": values[1],
        "active_n": nums[0],
        "placebo_n": nums[1],
        "unit": m.get("unitOfMeasure", ""),
    }


def analysis(m, n, groups, sel, values, papers):
    tests = m.get("analyses", [])
    estimate = lo = hi = p = other = interval = extra = method = ""
    if sel in {"missing", "paper"}:
        if tests:
            raise ValueError(n + " has a test")
        source = sel
        if sel == "paper":
            u = papers.loc[n]
            estimate, lo, hi, p, extra = u.estimate, u.lower95, u.upper95, u.p, u.source
    else:
        i = int(sel)
        a = tests[i]
        if set(a["groupIds"]) != set(arms("OG", groups)):
            raise ValueError(n + " analysis arms")
        source = "registry"
        method = a.get("statisticalMethod", "")
        estimate = a.get("paramValue", "")
        if not estimate:
            if n not in {"NCT00433160", "NCT00679627", "NCT00762411", "NCT02080364"}:
                raise ValueError(n + " estimate")
            estimate = str(
                Decimal(values["active_value"]) - Decimal(values["placebo_value"])
            )
            source = "registry_test_displayed_delta"
        p = a.get("pValue", "").strip().replace(" ", "")
        total = a.get("ciPctValue")
        low = a.get("ciLowerLimit", "")
        high = a.get("ciUpperLimit", "")
        if bool(low) != bool(high):
            raise ValueError("Partial interval")
        if low:
            if a.get("ciNumSides", "TWO_SIDED") != "TWO_SIDED":
                raise ValueError(n + " CI")
            if total == "95":
                lo, hi = low, high
                interval = "credible" if n == BAYES else "confidence"
            else:
                other = f"{total}% [{low}, {high}]"
        if n == BAYES:
            if "posterior" not in a["groupDescription"]:
                raise ValueError(n)
            other = f"Pr(effect over 75 mL)={p}"
            p = ""
        if n == ONE_SIDED:
            if "1-sided" not in a["pValueComment"]:
                raise ValueError(n)
            other += f", one-sided P={p}"
            p = ""
        if (
            n == RILA
            and "positive treatment difference indicates benefit"
            not in a["estimateComment"]
        ):
            raise ValueError("Direction")
        if "1-sided" in a.get("pValueComment", "") and p:
            raise ValueError("One sided P")
    if lo and not interval:
        interval = "confidence"
    return {
        "source": source,
        "citation": extra,
        "analysis_index": sel,
        "method": method,
        "estimate": estimate,
        "lower95": lo,
        "upper95": hi,
        "interval_type": interval,
        "p": p,
        "not_tested_as_95_or_p": other,
    }


def adverse(study, n, groups):
    # Event IDs are independent of the outcomes table. Summation is only across disjoint strata.
    ids = {
        "NCT02105948": ["13", "02"],
        "NCT00762411": ["1", "0"],
        "NCT01712074": ["1", "2"],
        "NCT05267535": ["1", "0"],
    }.get(n, list(groups))
    result = {}
    ev = study["adverseEventsModule"]["eventGroups"]
    for group, idx in zip(["active", "placebo"], ids, strict=True):
        keys = arms("EG", idx)
        rows = [get(ev, "id", k) for k in keys]
        affected = sum(int(u["seriousNumAffected"]) for u in rows)
        num = sum(int(u["seriousNumAtRisk"]) for u in rows)
        if not 0 <= affected <= num or num < 1:
            raise ValueError(n + " adverse")
        result[group + "_event_groups"] = "|".join(keys)
        result[group + "_serious"] = affected
        result[group + "_safety_n"] = num
    return result


def adjudicate(row, plan, papers):
    n = row.trial
    groups, sel, kind, expected, note = plan[n]
    study = local(n, "results")
    outcomes = study["outcomeMeasuresModule"]["outcomeMeasures"]
    primary = [(j, m) for j, m in enumerate(outcomes, 1) if m["type"] == "PRIMARY"]
    j, m = primary[row.primary_ordinal - 1]
    values = summary(m, n, groups, expected)
    result = analysis(m, n, groups, sel, values, papers)
    events = adverse(study, n, groups)
    order = "placebo" if n == "NCT02670083" else "active"
    scale = "ratio" if kind == "R" else "difference"
    follows = "higher" if n == RILA else row.favors

    def verdict_for(favors):
        return decision(
            favors=favors,
            order=order,
            scale=scale,
            estimate=result["estimate"],
            low=result["lower95"],
            high=result["upper95"],
            two_sided_p=result["p"],
        )

    label = verdict_for(follows)
    return {
        "trial": n,
        "parent": row.parent,
        "name": row.name,
        "family": row.family,
        "measure": row.measure,
        "visit": row.visit,
        "protocol_arm": row.protocol_arm,
        "outcome_index": j,
        "outcome": label,
        "first_coding": verdict_for(row.favors),
        "favors": follows,
        "scale": scale,
        "first": order,
        **values,
        **result,
        **events,
        "note": note,
        "record": row.registry + "?tab=results",
    }


def run(write):
    snapshots("results", False, False)
    plan = specs()
    papers = pd.read_csv(
        HERE / "papers.csv", dtype=str, keep_default_na=False
    ).set_index("trial")
    if (
        set(plan) != set(selected_rows().trial)
        or set(papers.index) != {k for k, v in plan.items() if v[1] == "paper"}
        or not papers.index.is_unique
    ):
        raise ValueError("Different selections")
    for d in PROJECTS:
        root = therapy(d)
        panel = pd.read_csv(root / "populations.csv", keep_default_na=False)
        df = pd.DataFrame([adjudicate(row, plan, papers) for row in panel.itertuples()])
        if not df.trial.is_unique or set(df.trial) != set(
            selected_rows().query("study==@d").trial
        ):
            raise ValueError("Mismatch")
        save(root / "adjudicated.csv", df, write)
        print(d, pd.crosstab(df.family, df.outcome).to_string(), flush=True)
        print("Unresolved", list(df[df.outcome == "unknown"].name), flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    run(ap.parse_args().write)

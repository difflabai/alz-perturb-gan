"""Assemble direct and add-on comparisons from protocol fields only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import everyday_screen as s
    from context_data import publish
    from everyday_screen import HERE, D, cd, read, stamp
require_local(s, cd)
P = HERE / "comparators"
PLAN = {
    "osteo": "be706c29de9df4d175048af0f9c5f75939b1d3cf",
    "alz": "3f9c2339de208c4a51f641e0226d2341a0823d7f",
    "copd": "5e1281750b4e5a30c6aaa4458ce8f6bb5e140976",
}
COUNT = {"copd": (35, 22), "osteo": (14, 12), "alz": (21, 14)}
ADDED = ["placebo", "added"]
DESIGNS = [*ADDED, "head"]
OTHER = [
    "dose",
    "form",
    "product",
    "device",
    "pooled",
    "extension",
    "withdrawal",
    "sequence",
]
FILES = ["review.csv", "protocols.csv", "targets.csv", "links.csv", "panel.csv"]


def assignments():
    a = read(HERE / "comparators_review.csv")
    b = read(s.OUT / "screen.csv")
    b = b[b.matches.ne("") & b.reason.eq("placebo")].drop(columns="reason")
    if not (
        set(a.trial) == set(b.trial)
        and len(a) == len(b) == COUNT[D][0]
        and a.trial.is_unique
        and a.design.isin([*DESIGNS, *OTHER, "exclude"]).all()
        and a.note.ne("").all()
    ):
        raise ValueError("All records require an adjudication")
    t = a.merge(b, on="trial", validate="1:1")
    t = t.sort_values("trial", ignore_index=True)
    if t.trial.isin(read(s.OUT / "protocols.csv").trial).any():
        raise ValueError("Trial seen in previous panel")
    return t


def arm(groups, pos, doc):
    i = int(pos)
    if i == 0:
        if doc["identificationModule"]["nctId"] not in ("NCT02477800", "NCT02484547"):
            raise ValueError("Unnamed control")
        if not any(
            x["name"].lower() == "placebo"
            for x in doc["armsInterventionsModule"]["interventions"]
        ):
            raise ValueError("No placebo documented")
        return "Placebo listed with both doses"
    if not 0 < i <= len(groups):
        raise ValueError("Missing protocol arm")
    return groups[i - 1]["label"]


def trial_records(t, root):
    idx = read(s.PRIOR / "search.csv").set_index("trial", verify_integrity=True)
    if json.loads((root / "version.json").read_bytes()) != s.VERSION_CT:
        raise ValueError("Snapshot")
    rows = []
    for r in t.itertuples():
        path = root / D / (r.trial + ".json")
        if idx.at[r.trial, "protocol_sha256"] != stamp(path):
            raise ValueError("Wrong protocol")
        x = json.loads(path.read_bytes())
        doc = x["protocolSection"]
        if "resultsSection" in x or doc["identificationModule"]["nctId"] != r.trial:
            raise ValueError("Not blinded")
        if r.design == "exclude":
            continue
        if (
            r.which not in r.matches.split("|")
            or r.active == r.control
            or r.benefit not in ("higher", "lower")
        ):
            raise ValueError("Invalid contrast")
        if r.design in DESIGNS and (
            not r.parent
            or not r.left
            or bool(r.against) != (r.design == "head")
            or r.against == r.parent
        ):
            raise ValueError("Molecule identity")
        m = doc["outcomesModule"][
            {"s": "secondaryOutcomes", "p": "primaryOutcomes"}[r.which[0]]
        ][int(r.which[1:]) - 1]
        groups = doc["armsInterventionsModule"]["armGroups"]
        ident = doc["identificationModule"]
        rows.append(
            {
                "trial": r.trial,
                "title": ident["briefTitle"],
                "condition": "|".join(doc["conditionsModule"]["conditions"]),
                "active_label": arm(groups, r.active, doc),
                "control_label": arm(groups, r.control, doc),
                "measure": m["measure"],
                "scheduled": m["timeFrame"],
                "updated": doc["statusModule"]["lastUpdatePostDateStruct"]["date"],
                "protocol_sha256": stamp(path),
            }
        )
    protocols = t.merge(pd.DataFrame(rows), on="trial", validate="1:1")
    if len(protocols) != COUNT[D][1]:
        raise ValueError("Unexpected protocol count")
    return protocols


def roster(t):
    paired = t[t.design.eq("head")]
    additions = t[t.design.isin(ADDED)]
    both = pd.concat(
        [additions, paired, paired.assign(left=paired.right, parent=paired.against)],
        ignore_index=True,
    )
    if (
        both.groupby("parent").left.nunique().max() != 1
        or both.groupby("left").parent.nunique().max() != 1
    ):
        raise ValueError("Inconsistent names")
    both = both.sort_values(
        ["enrolled", "trial"], ascending=[False, True], kind="stable"
    ).drop_duplicates("parent")
    return both.assign(drug=both.left, selected=True)


def sources():
    paths = [
        HERE / "COMPARATORS_PLAN.md",
        HERE / "comparators_review.csv",
        HERE / "comparators_panel.py",
        s.OUT / "source.json",
        *[P / n for n in FILES],
    ]
    return {
        "registration": PLAN[D],
        "files": {str(a.relative_to(HERE)): stamp(a) for a in paths},
    }


def frozen():
    s.frozen()
    if json.loads((P / "inputs.json").read_bytes()) != sources():
        raise ValueError("Panel changed")
    return read(P / "protocols.csv"), read(P / "targets.csv"), read(P / "panel.csv")


def run(root, check):
    s.frozen()
    t = assignments()
    u = trial_records(t, root)
    scores, links, panel = s.sources(roster(u))
    v = scores.merge(
        read(s.OUT / "targets.csv").query("parent != 'unresolved'"),
        on="parent",
        validate="1:1",
        suffixes=("", "_old"),
    )
    for key in [
        *cd.PAIRS,
        "other",
        "abundance",
        "popularity",
        "covered",
        "target",
        "gene",
        "mapped",
        "molecule",
    ]:
        np.testing.assert_array_equal(v[key], v[key + "_old"])
    scores["new"] = ~scores.parent.isin(v.parent)
    for dest, a in zip(FILES, [t, u, scores, links, panel], strict=True):
        publish(P / dest, a, check)
    publish(P / "inputs.json", sources(), check)
    frozen()
    print(D, len(t), len(u), len(scores), scores.mapped.sum(), len(panel), len(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))

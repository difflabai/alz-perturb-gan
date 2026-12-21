"""Lock 71 additional trial contrasts from intervention and event labels only."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import metabolic_panel as earlier
    from metabolic_panel import HERE, D, active, cd, publish, read, s, stamp
require_local(earlier, active, s, cd)
P = HERE / "additional"
PLAN = HERE / "ADDITIONAL_PLAN.md"
GROUPS = P / "groups.csv"
LOCK = P / "inputs.json"
FILES = ["protocols.csv", "targets.csv", "links.csv", "panel.csv"]
IDENTITY = {
    "ertugliflozin": "CHEMBL1770248",
    "bexagliflozin": "CHEMBL1808388",
    "glimepiride": "CHEMBL1481",
    "glipizide": "CHEMBL1073",
    "tirzepatide": "CHEMBL4297839",
}
TERMS = earlier.TERMS
ALIAS = {
    "empagliflozin": "empa",
    "dapagliflozin": "dapa",
    "saxagliptin": "saxa",
    "liraglutide": "lira",
    "placebo": "pla",
}
SCHEDULE = {"sglt": 36, "acute": 1, "glp": 12, "dpp": 7, "pair": 13, "peptide": 2}


def ids(text):
    names = str(text).split("+")
    if (
        not names
        or any(not re.fullmatch(r"[0-9]", v) for v in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Repeated group or malformed entry")
    return ["EG" + v.zfill(3) for v in names]


def arms():
    if (
        stamp(GROUPS)
        != "a165a421a27671195939bdf8031cf9af6a505184c8939954da0cf4c6d898146e"
        or stamp(PLAN)
        != "6d107a406a449db73273bccdaa47bd2fcbb79839492dfffca5e2825906445ee5"
    ):
        raise ValueError("Check the original roster")
    x = read(GROUPS)
    first = earlier.arms()
    if (
        x.series.value_counts().to_dict() != SCHEDULE
        or not x.trial.is_unique
        or set(x.trial) & set(first.trial)
    ):
        raise ValueError("Different trial set")
    for r in x.itertuples():
        if (
            set(ids(r.a)) & set(ids(r.b))
            or r.left == r.right
            or (r.right == "placebo") != (r.series not in ("pair", "peptide"))
        ):
            raise ValueError("Reused group")
    return x


def match(drug, title, id):
    text = title.lower()
    if id == "NCT03136484":
        if (
            text
            != {
                "canagliflozin": "canagliflozin + semaglutide placebo",
                "semaglutide": "semaglutide + canagliflozin placebo",
            }[drug]
        ):
            raise ValueError("Check double dummy")
        return
    short = ALIAS.get(drug, drug)
    if not re.search(r"\b(?:" + drug + "|" + short + r")(?=\W|\d|$)", text) or (
        drug != "placebo" and "placebo" in text
    ):
        raise ValueError("Unmatched drug " + id + " " + title)
    if id == "NCT01106690" and "to week 26" not in text:
        raise ValueError("Sitagliptin extension")
    if id == "NCT01986881" and "overall cardiovascular" not in text:
        raise ValueError("Overlapping sub-study")


def identify(e, r):
    groups = {k["id"]: k for k in e["eventGroups"]}
    if len(groups) != len(e["eventGroups"]):
        raise ValueError("Duplicate event groups")
    out = []
    for which, role in [(r.a, r.left), (r.b, r.right)]:
        names = []
        for k in ids(which):
            title = groups[k]["title"]
            match(role, title, r.trial)
            names.append(title)
        out.append(" | ".join(names))
    return tuple(out)


def protocols(x, records):
    prior = set(read(earlier.SOURCE / "cohort.csv").trial)
    rows = []
    for r in x.itertuples():
        t = records[r.trial]
        p = t["protocolSection"]
        e = t["resultsSection"]["adverseEventsModule"]
        d = p["designModule"]
        info = d["designInfo"]
        if (
            info["allocation"] != "RANDOMIZED"
            or info["interventionModel"] != "PARALLEL"
            or info["maskingInfo"]["masking"] not in {"DOUBLE", "TRIPLE", "QUADRUPLE"}
            or d["enrollmentInfo"]["type"] != "ACTUAL"
        ):
            raise ValueError("Unexpected design")
        if any(
            u.keys() - {"term", "assessmentType"} for u in e["seriousEvents"]
        ) or any(u.keys() - {"id", "title", "description"} for u in e["eventGroups"]):
            raise ValueError("Records contain more than labels")
        left, right = identify(e, r)
        terms = [u.get("term", "").casefold() for u in e["seriousEvents"]]
        if any(terms.count(k.lower()) > 1 for k in TERMS):
            raise ValueError("Nonunique term")
        rows.append(
            dict(
                trial=r.trial,
                updated=p["statusModule"]["lastUpdatePostDateStruct"]["date"],
                enrolled=d["enrollmentInfo"]["count"],
                masking=info["maskingInfo"]["masking"],
                left_group=left,
                right_group=right,
                window=e.get("timeFrame", ""),
                title=p["identificationModule"]["briefTitle"],
                conditions=" | ".join(p["conditionsModule"]["conditions"]),
                previous=r.trial in prior,
                **{z: z.lower() in terms for z in TERMS},
            )
        )
    t = x.merge(pd.DataFrame(rows), on="trial", validate="one_to_one")
    if t.enrolled.sum() != 86790 or t[TERMS].sum().tolist()[::2] != [50, 25, 5]:
        raise ValueError("Unexpected trial inventory")
    return t


def parents(t):
    a = earlier.arms()
    drug = dict(zip(a.drug, a.parent, strict=True)) | IDENTITY
    rows = []
    for name in sorted((set(t.left) | set(t.right)) - {"placebo"}):
        q = t[(t.left == name) | (t.right == name)]
        rows.append(
            {
                "parent": drug[name],
                "trial": "|".join(q.trial),
                "drug": name,
                "enrolled": q.enrolled.sum(),
                "previous": q.previous.any(),
                "other_review": False,
                "selected": True,
            }
        )
    v = pd.DataFrame(rows)
    if len(v) != 17 or not v.parent.is_unique:
        raise ValueError("Unexpected parent count")
    return v


def receipt():
    files = [
        PLAN,
        GROUPS,
        earlier.RECEIPT,
        HERE / "additional_panel.py",
        *[P / v for v in FILES],
    ]
    return {
        "plan": {
            "copd": "8661e57e70c15806d5e710f0fdd492cf2d149c55",
            "osteo": "e95e05f09db645a77491b3f8146c5c590cbe9303",
            "alz": "46bf25a60e5042fa8249342f2891cf534b850588",
        }[D],
        "files": {str(f.relative_to(HERE)): stamp(f) for f in files},
    }


def frozen():
    earlier.frozen()
    arms()
    if json.loads(LOCK.read_bytes()) != receipt():
        raise ValueError("Changed trial inputs")
    return read(P / FILES[0]), read(P / FILES[1]), read(P / FILES[3])


def run(cache, check):
    active.configuration()
    _, _, original = earlier.frozen()
    x = arms()
    if cache:
        t = protocols(x, earlier.label_rows(cache, set(x.trial)))
    elif check:
        t = frozen()[0]
    else:
        raise ValueError("Require label archive")
    u, links, all_small = s.sources(parents(t))
    if len(all_small) != 12 or set(all_small.key) - set(original.key) != set(
        IDENTITY.values()
    ) - {IDENTITY["tirzepatide"]}:
        raise ValueError("Unexpected number of small molecules")
    repeat = "CHEMBL2048484"
    molecules = all_small[~all_small.key.isin(original.key) | all_small.key.eq(repeat)]
    for r in all_small.itertuples():
        ref = u.loc[u.parent.eq(r.key), "drug"].item()
        if ref != r.name.removesuffix(" anhydrous") and ref != r.name:
            raise ValueError("Alias " + ref + " " + r.name)
        if r.key in set(original.key):
            a = original[original.key == r.key].iloc[0]
            for k in ("smiles", "inchikey", "name", "um"):
                if a[k] != getattr(r, k):
                    raise ValueError("Changed parent")
    for n, v in zip(FILES, [t, u, links, molecules], strict=True):
        publish(P / n, v, check)
    publish(LOCK, receipt(), check)
    frozen()
    print(
        D,
        len(t),
        "trials",
        t.previous.sum(),
        "previously listed",
        len(molecules),
        "inference parents",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    if opts.check and not opts.cache:
        frozen()
    else:
        run(**vars(opts))

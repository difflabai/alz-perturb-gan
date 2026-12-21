"""Reserve randomized arms, targets and molecules. Never use numerical event results here."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import active_receipts
    import active_release as active
    import everyday_screen as s
    from context_data import publish
    from everyday_screen import HERE, D, cd, read, stamp
require_local(s, cd, active, active_receipts)

P = HERE / "metabolic"
REGISTER = P / "arms.csv"
PLAN = HERE / "METABOLIC_PLAN.md"
SOURCE = HERE.parent / "trial_events"
RECEIPT = P / "inputs.json"
LABELS = {
    "copd": [
        "Chronic obstructive pulmonary disease",
        "Infective exacerbation of chronic obstructive airways disease",
    ],
    "osteo": ["Hip fracture", "Femoral neck fracture"],
    "alz": ["Dementia Alzheimer's type", "Dementia"],
}
TERMS = [t for pair in LABELS.values() for t in pair]
FILES = ["protocols.csv", "targets.csv", "links.csv", "panel.csv"]


def arms():
    if (
        stamp(REGISTER)
        != "5f914a9cd91a366c48ebd074ff1ca9c1b865c423e84e1c27c885f4e4704fe52f"
        or stamp(PLAN)
        != "5782b0416257276581916bb6e7a46243d2dbc27bd01869f7aa3d2ba99dbce3b2"
    ):
        raise ValueError("Changed selection")
    a = read(REGISTER)
    if (
        len(a) != 26
        or not a.trial.is_unique
        or a.parent.nunique() != 15
        or a.drug.nunique() != 15
        or a.active.eq(a.control).any()
    ):
        raise ValueError("Repeated or ambiguous arms")
    return a


def label_rows(cache, keep):
    pages = SOURCE / "pages.csv"
    if (
        stamp(pages)
        != "9e1713cfba049e81344de7ce04093913e0837a4322f7db987bf0fda0ce145494"
    ):
        raise ValueError("Different trial list")
    found = {}
    total = 0
    for r in read(pages).itertuples():
        data = gzip.decompress((cache / r.page).read_bytes())
        if hashlib.sha256(data).hexdigest() != r.sha256:
            raise ValueError("Different trial batch")
        page = json.loads(data)
        total += len(page["studies"])
        for t in page["studies"]:
            k = t["protocolSection"]["identificationModule"]["nctId"]
            if k in keep:
                if k in found:
                    raise ValueError("Duplicate trial")
                found[k] = t
    if total != 40836 or set(found) != keep:
        raise ValueError("Incomplete trial list")
    return found


def verify(e, r):
    groups = {x["id"]: x for x in e["eventGroups"]}
    if len(e["eventGroups"]) != 2 or set(groups) != {r.active, r.control}:
        raise ValueError("Ambiguous arms")
    a = groups[r.active]["title"]
    b = groups[r.control]["title"]
    alias = r.drug if r.drug != "dapagliflozin" else "dapa(?:gliflozin)?"
    if (
        not re.search(r"\b" + alias + r"\b", a.lower())
        or "placebo" in a.lower()
        or "placebo" not in b.lower()
    ):
        raise ValueError(f"Different groups {r.trial} {a}, {b}")
    return a, b


def protocols(a, records):
    past = set(read(SOURCE / "cohort.csv").trial)
    rows = []
    for r in a.itertuples():
        t = records[r.trial]
        p = t["protocolSection"]
        e = t["resultsSection"]["adverseEventsModule"]
        d = p["designModule"]
        n = d["enrollmentInfo"]["count"]
        info = d["designInfo"]
        if (
            info["allocation"] != "RANDOMIZED"
            or info["interventionModel"] != "PARALLEL"
            or info["maskingInfo"]["masking"] not in {"DOUBLE", "TRIPLE", "QUADRUPLE"}
            or n < 3000
            or d["enrollmentInfo"]["type"] != "ACTUAL"
        ):
            raise ValueError("Unexpected design")
        inter = p["armsInterventionsModule"]["interventions"]
        names = " | ".join(v["name"] for v in inter)
        if r.drug not in names.lower() or "placebo" not in names.lower():
            raise ValueError("Invalid intervention")
        active, control = verify(e, r)
        terms = [t["term"].lower() for t in e["seriousEvents"]]
        if any(t.keys() - {"term", "assessmentType"} for t in e["seriousEvents"]):
            raise ValueError("Records contain more than labels")
        if any(terms.count(z.lower()) > 1 for z in TERMS):
            raise ValueError("Duplicate term")
        rows.append(
            dict(
                trial=r.trial,
                title=p["identificationModule"]["briefTitle"],
                conditions=" | ".join(p["conditionsModule"]["conditions"]),
                updated=p["statusModule"]["lastUpdatePostDateStruct"]["date"],
                enrolled=n,
                masking=info["maskingInfo"]["masking"],
                interventions=names,
                active_label=active,
                control_label=control,
                active_detail=e["eventGroups"][
                    [g["id"] for g in e["eventGroups"]].index(r.active)
                ].get("description", ""),
                window=e.get("timeFrame", ""),
                previous=r.trial in past,
                **{z: z.lower() in terms for z in TERMS},
            )
        )
    b = a.merge(pd.DataFrame(rows), on="trial", validate="one_to_one")
    if b.enrolled.sum() != 213111 or b[TERMS].sum().tolist() != [
        26,
        19,
        25,
        24,
        14,
        19,
    ]:
        raise ValueError("Changed enrollment or term coverage")
    return b


def summary(t):
    v = t.groupby(["group", "drug", "parent"], as_index=False).agg(
        trial=("trial", lambda z: "|".join(sorted(z))),
        previous=("previous", "any"),
        enrolled=("enrolled", "sum"),
    )
    if len(v) != 15 or not v.parent.is_unique:
        raise ValueError("Wrong drug list")
    return v.assign(selected=True, other_review=False)


def receipt():
    files = [
        REGISTER,
        PLAN,
        SOURCE / "pages.csv",
        SOURCE / "cohort.csv",
        s.OUT / "source.json",
        HERE / "metabolic_panel.py",
        HERE / "everyday_screen.py",
        *(P / n for n in FILES),
    ]
    return {
        "plan": {
            "osteo": "4b1f56d63a1c464de076b37342038036f1e9c411",
            "copd": "b21ed1fb47d98eec21597b1e6a6d99e174eb743e",
            "alz": "90e9057afde8f16852b190fefd3a1dbaffd78da3",
        }[D],
        "release": active.RELEASE,
        "wheel": active.WHEEL_SHA256,
        "files": {str(k.relative_to(HERE.parent)): stamp(k) for k in files},
    }


def frozen():
    arms()
    s.frozen()
    if json.loads(RECEIPT.read_bytes()) != receipt():
        raise ValueError("Different panel")
    return read(P / "protocols.csv"), read(P / "targets.csv"), read(P / "panel.csv")


def run(cache, check):
    active.configuration()
    s.frozen()
    a = arms()
    if cache is None:
        if not check:
            raise ValueError("Provide the registry label archive")
        t = frozen()[0]
    else:
        t = protocols(a, label_rows(cache, set(a.trial)))
    u = summary(t)
    scores, links, panel = s.sources(u)
    scores = scores.drop(columns="other_review").merge(
        u[["parent", "group"]], on="parent", validate="one_to_one"
    )
    names = dict(zip(scores.parent, scores.drug, strict=True))
    if (
        len(panel) != 9
        or set(panel.key) != set(u.loc[u.group.ne("glp"), "parent"])
        or any(
            names[r.key] != r.name.removesuffix(" anhydrous")
            for r in panel.itertuples()
        )
    ):
        raise ValueError("Wrong molecular identity")
    for name, table in zip(FILES, [t, scores, links, panel], strict=True):
        publish(P / name, table, check)
    publish(RECEIPT, receipt(), check)
    frozen()
    print(
        D,
        "enrollment",
        t.enrolled.sum(),
        "past matches",
        t.previous.sum(),
        "target links",
        scores.mapped.sum(),
        "measured",
        scores.covered.sum(),
        "distinct",
        scores.generated.nunique(),
        "molecules",
        len(panel),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check and args.cache is None:
        frozen()
    else:
        run(**vars(args))

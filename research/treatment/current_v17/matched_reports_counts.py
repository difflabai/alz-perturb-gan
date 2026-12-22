"""Audit disjoint trial groups and bound the number of people across related labels."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import additional_events as ae
    import matched_reports_infer as model
require_local(ae, model)
P, HERE, read, publish, stamp, D = (
    model.P,
    model.HERE,
    model.read,
    model.publish,
    model.stamp,
    model.D,
)
INPUT = P / "inputs"
LOCK = P / "counts.json"
FOCUS = {
    "copd": "Chronic obstructive pulmonary disease",
    "osteo": "Hip fracture",
    "alz": "Dementia Alzheimer's type",
}
EXTRA = {
    "copd": [
        "Infective exacerbation of chronic obstructive airways disease",
        *ae.FLARES,
    ],
    "osteo": [
        "Femoral neck fracture",
        "Pertrochanteric fracture of femur, closed",
        "Intertrochanteric fracture",
        "Trochanteric fracture",
    ],
    "alz": [
        "Dementia",
        "Mixed dementia",
        "Vascular dementia",
        "Dementia with Lewy bodies",
        "Frontotemporal dementia",
        "Senile dementia",
        "Alcohol induced persisting dementia",
    ],
}
CHECKS = [
    "Cognitive disorder",
    "Amnesia",
    "Memory impairment",
    "Delirium",
    "Femur fracture",
    "Pelvic fracture",
    "Fall",
    "Hypoglycaemia",
    "Hypoglycemia",
    "Severe hypoglycemia",
    "Diabetic ketoacidosis",
    "Ketoacidosis",
    ae.TOTAL,
    ae.DEATHS,
]
LINKS = {
    "NCT00790205": "sitagliptin",
    "NCT01131676": "empagliflozin",
    "NCT01986881": "ertugliflozin",
}
PLACEBO = list(LINKS)
PROJECTS = tuple(FOCUS)
ALL = [t for d in PROJECTS for t in [FOCUS[d], *EXTRA[d]]] + CHECKS
SOURCES = {
    "previous": HERE / "diabetes_choice",
    "injury": INPUT,
    "other": HERE / "additional",
    "initial": HERE / "metabolic",
}
OUT = ["protocols", "terms", "group_bounds", "bounds"]
SOURCE_HASH = {
    "arms": "fa1af1d3f6e9e253b4c14e98df68d77b5600f97d0d30c3db3f34a3f800624d93",
    "protocols": "463af2152e544c9c48a36fd7480c26a3a35d70fa94bd6b2bb19cbbb04088bfee",
    "sources": "76d9124101ee00cd90e512a2f945081cbdac882c60db88a0c49070ae648bdffb",
}


def ids(code):
    return "+".join(ae.prep.ids(code))


def roster():
    if {k: stamp(INPUT / (k + ".csv")) for k in SOURCE_HASH} != SOURCE_HASH:
        raise ValueError("Changed fracture comparison")
    rows = []
    seen = set()
    for source, path in SOURCES.items():
        prev = source == "previous"
        x = read(path / ("arms.csv" if prev else "protocols.csv"))
        logs = read(path / "sources.csv").set_index("trial", verify_integrity=True)
        for r in x.itertuples():
            if (
                source in ("other", "initial")
                and r.trial not in PLACEBO
                and (source == "initial" or r.series != "pair")
            ):
                continue
            if r.trial in seen:
                if source != "other":
                    raise ValueError("Repeated assignment")
                continue
            if prev:
                left, right, first, second, labels, other, mask, n = (
                    r.first,
                    r.second,
                    r.first_id,
                    r.second_id,
                    r.first_arm,
                    r.second_arm,
                    r.mask,
                    r.size,
                )
            elif source == "initial":
                left, right, first, second, labels, other, mask, n = (
                    r.drug,
                    "placebo",
                    r.active,
                    r.control,
                    r.active_label,
                    r.control_label,
                    r.masking,
                    r.enrolled,
                )
            else:
                left, right, first, second, labels, other, mask, n = (
                    r.left,
                    r.right,
                    ids(r.a),
                    ids(r.b),
                    r.left_group,
                    r.right_group,
                    (r.mask if source == "injury" else r.masking),
                    r.enrolled,
                )
            code = logs.loc[r.trial]
            if code["posted" if prev else "updated"] != r.updated:
                raise ValueError("Mismatched registry versions")
            if (
                not first
                or not second
                or len(set((first + "+" + second).split("+")))
                != len((first + "+" + second).split("+"))
            ):
                raise ValueError("Arm overlap")
            if (
                left == right
                or (r.trial in LINKS) != (right == "placebo")
                or LINKS.get(r.trial, left) != left
            ):
                raise ValueError("Comparison changed")
            seen.add(r.trial)
            stage = "placebo" if r.trial in LINKS else "original" if prev else "added"
            rows.append(
                {
                    "trial": r.trial,
                    "source": source,
                    "stage": stage,
                    "first": left,
                    "second": right,
                    "a": first,
                    "b": second,
                    "first_label": labels,
                    "second_label": other,
                    "size": n,
                    "mask": mask,
                    "updated": r.updated,
                    "sha256": code.sha256,
                    "window": code.window,
                }
            )
    x = pd.DataFrame(rows)
    if (
        x.stage.value_counts().to_dict() != {"original": 11, "added": 19, "placebo": 3}
        or not x.trial.is_unique
    ):
        raise ValueError("Unexpected groups")
    return x


def registry(row, archive, active):
    if row.source == "previous":
        raw = json.dumps(
            active[row.trial], sort_keys=True, separators=(",", ":")
        ).encode()
    else:
        folder = {"initial": "events", "other": "followup", "injury": "fall"}[
            row.source
        ]
        raw = gzip.decompress(
            (archive / folder / (row.trial + ".json.gz")).read_bytes()
        )
    if hashlib.sha256(raw).hexdigest() != row.sha256:
        raise ValueError("Changed source " + row.trial)
    obj = json.loads(raw)
    evt = obj["resultsSection"]["adverseEventsModule"]
    if (
        ae.nct(obj) != row.trial
        or obj["protocolSection"]["statusModule"]["lastUpdatePostDateStruct"]["date"]
        != row.updated
        or evt.get("timeFrame", "") != row.window
    ):
        raise ValueError("Different registration")
    names = {r["id"]: r["title"] for r in evt["eventGroups"]}
    for which, title in [(row.a, row.first_label), (row.b, row.second_label)]:
        if " | ".join(names[k] for k in which.split("+")) != title:
            raise ValueError("Different active period " + row.trial)
    return {
        **evt,
        "seriousEvents": [
            {**r, "term": " ".join(r["term"].split())}
            for r in evt.get("seriousEvents", [])
        ],
    }


def extract(row, evt):
    people = ae.entries(evt, ae.TOTAL)[0]
    for term in ALL:
        cells, meta, known = ae.entries(evt, term)
        for side, keys in [("first", row.a), ("second", row.b)]:
            for key in keys.split("+"):
                y, n = ae.cell(cells, key)
                ok = y is not None and n is not None and n > 0
                serious, total = ae.cell(people, key)
                if (
                    ok
                    and term != ae.DEATHS
                    and (
                        (total is not None and n != total)
                        or (serious is not None and y > serious)
                    )
                ):
                    raise ValueError("Event count inconsistent with serious risks")
                yield dict(
                    trial=row.trial,
                    side=side,
                    arm=key,
                    term=term,
                    status="complete" if ok else "partial" if known else "absent",
                    affected=y,
                    denom=n,
                    **meta,
                )


def bounds(group):
    v = group.loc[group.status.ne("absent")]
    missing = {"lower": None, "upper": None, "n": None}
    if v.empty:
        return dict(status="absent", terms=0, **missing)
    if not v.status.eq("complete").all():
        return dict(status="partial", terms=len(v), **missing)
    if v.denom.nunique() != 1 or not v.term.is_unique:
        raise ValueError("Incompatible groups")
    n = int(v.denom.iloc[0])
    if (
        not v.affected.between(0, n).all()
        or not v.affected.eq(v.affected.astype(int)).all()
        or n <= 0
    ):
        raise ValueError("Invalid bounds")
    return {
        "status": "complete",
        "terms": len(v),
        "lower": int(v.affected.max()),
        "upper": min(int(v.affected.sum()), n),
        "n": n,
    }


def sets():
    for d in PROJECTS:
        yield d, "exact", [FOCUS[d]]
        yield d, "expanded", [FOCUS[d], *EXTRA[d]]
    for term in CHECKS:
        yield "context", term, [term]


def arms(terms):
    for (trial, side, arm), g in terms.groupby(["trial", "side", "arm"], sort=False):
        if set(g.term) != set(ALL) or not g.term.is_unique:
            raise ValueError("Incomplete codebook")
        for d, measure, labels in sets():
            w = g[g.term.isin(labels)]
            yield dict(
                trial=trial, side=side, arm=arm, disease=d, measure=measure, **bounds(w)
            )


def aggregate(protocols, groups):
    ix = protocols.set_index("trial", verify_integrity=True)
    for (trial, d, measure), g in groups.groupby(
        ["trial", "disease", "measure"], sort=False
    ):
        row = ix.loc[trial]
        out = {
            "trial": trial,
            "disease": d,
            "measure": measure,
            "stage": row.stage,
            "first": row["first"],
            "second": row["second"],
        }
        available = g.status.eq("complete").all()
        out["status"] = (
            "complete"
            if available
            else "absent"
            if g.status.eq("absent").all()
            else "partial"
        )
        for side, col in [("a", "first"), ("b", "second")]:
            u = g[g.side.eq(col)]
            if not u.arm.is_unique or set(u.arm) != set(row[side].split("+")):
                raise ValueError("Incomplete arms")
            for name in ("lower", "upper", "n"):
                out[side + "_" + name] = int(u[name].sum()) if available else None
        if available and (out["a_n"] + out["b_n"] > row["size"]):
            raise ValueError("Overlapping denominators")
        yield out


def evidence():
    files = [
        Path(__file__),
        model.PLAN,
        HERE / "additional_events.py",
        *[p / "sources.csv" for p in SOURCES.values()],
        *[
            p / ("arms.csv" if s == "previous" else "protocols.csv")
            for s, p in SOURCES.items()
        ],
        INPUT / "arms.csv",
        *[P / (k + ".csv") for k in OUT],
    ]
    return {str(f.relative_to(HERE)): stamp(f) for f in files}


def as_int(frame):
    for col in (
        "affected",
        "denom",
        "lower",
        "upper",
        "n",
        "a_lower",
        "a_upper",
        "a_n",
        "b_lower",
        "b_upper",
        "b_n",
    ):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype("Int64")
    return frame


def frozen(check=True):
    if evidence() != json.loads(LOCK.read_bytes()):
        raise ValueError("Changed aggregated counts")
    df = roster()
    terms = as_int(
        read(P / "terms.csv").replace({"affected": {"": None}, "denom": {"": None}})
    )
    if check:
        save(df, terms, True)
    return read(P / "bounds.csv")


def save(df, terms, check):
    g = pd.DataFrame(arms(terms))
    v = pd.DataFrame(aggregate(df, g))
    for name, t in zip(OUT, [df, terms, g, v], strict=True):
        publish(P / (name + ".csv"), as_int(t), check)
    publish(LOCK, evidence(), check)
    print(D, len(df), "comparisons", len(g), "arm summaries", len(v), "contrasts")


def run(archive, active, check):
    df = roster()
    items = json.loads(gzip.decompress((active / "counts.json.gz").read_bytes()))[
        "body"
    ]["studies"]
    index = {ae.nct(t): t for t in items}
    if len(index) != len(items) or set(index) != set(
        df[df.source.eq("previous")].trial
    ):
        raise ValueError("Different direct trial panel")
    terms = pd.DataFrame(
        row for r in df.itertuples() for row in extract(r, registry(r, archive, index))
    )
    save(df, terms, check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--active", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.archive and args.active:
        run(args.archive, args.active, args.check)
    elif not args.archive and not args.active:
        frozen()
    else:
        cli.error("Pass both archive directories")

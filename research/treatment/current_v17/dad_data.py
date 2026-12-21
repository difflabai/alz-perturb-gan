"""Find the same daily function instrument across all registered study outcomes."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_data as old
    import linked_fit as a
    from linked_fit import HERE, publish, read, stamp
require_local(old, a)
OUT = HERE / "dad"
STUDIES = HERE / "dad_review.csv"
PLAN = HERE / "DAD_PLAN.md"
GL = "NCT00679627"
JP = "NCT00814801"
SAM = "NCT00895895"
RSG = "NCT00428090"
VAL = "NCT04770220"
SKIP = "NCT01429623"
DAD = re.compile(r"\bDAD\b|disability assess", re.IGNORECASE)
FILES = [
    PLAN,
    STUDIES,
    HERE / "dad_data.py",
    *old.FILES[:3],
    HERE / "comparators" / "panel.csv",
]
IDENT = ["trial", "key", "drug", "x"]


def registry(folder):
    table = read(old.FILES[0])
    out = {}
    if len(table) != 78 or not table.trial.is_unique:
        raise ValueError("Wrong source universe")
    for r in table.itertuples():
        f = folder / "outcomes" / (r.trial + ".json")
        if stamp(f) != r.outcomes_sha256:
            raise ValueError("Changed trial " + r.trial)
        obj = json.loads(f.read_bytes())
        if obj["protocolSection"]["identificationModule"]["nctId"] != r.trial:
            raise ValueError("Trial ID")
        data = obj["resultsSection"]
        outcomes = data["outcomeMeasuresModule"]["outcomeMeasures"]
        if any(DAD.search(m["title"]) for m in outcomes):
            out[r.trial] = data
    return out


def one(seq, **filters):
    (v,) = [x for x in seq if all(x[k] == y for k, y in filters.items())]
    return v


def number(x):
    return float(x) if x not in (None, "") else ""


def arm(index):
    return f"OG{index:03d}"


def row(m, which):
    rows = [(c, k) for c in m["classes"] for k in c["categories"]]
    if not 1 <= which <= len(rows):
        raise ValueError("Missing subgroup/visit")
    c, k = rows[which - 1]
    tag = " ".join(v.get("title", "") for v in (c, k)).strip()
    return tag, c, k


def member(m, c, k, tag, j):
    g = arm(j)
    group = one(m["groups"], id=g)
    d, source = m, "overall"
    for loc, name in ((c, "class"), (k, "category")):
        if loc.get("denoms"):
            d, source = loc, name
    n = int(one(d["denoms"][0]["counts"], groupId=g)["value"])
    # The selected DAD row in the 24-week rosiglitazone trial embeds the visit counts.
    if "n=" in tag:
        if re.fullmatch(r"DAD, W24, n=\d+,\d+,\d+,\d+", tag) is None:
            raise ValueError("Unknown count string")
        n = int(tag.split("n=")[1].split(",")[j])
        source = "label"
    item = one(k["measurements"], groupId=g)
    if n < 1:
        raise ValueError("No people")
    return group["title"], float(item["value"]), float(item["spread"]), n, source


def report(m, r, active, kind):
    ids = {arm(active), arm(int(r.placebo))}
    options = [v for v in m.get("analyses", []) if set(v["groupIds"]) == ids]
    if len(options) > 1:
        token = "Full population" if kind == "x" else r.visit
        options = [
            v
            for v in options
            if token.lower()
            in (
                v.get("pValueComment", "") + " " + v.get("groupDescription", "")
            ).lower()
        ]
    if not options and r.trial == "NCT00423085" and not m.get("analyses"):
        return {}
    (z,) = options
    if "ciLowerLimit" in z and (
        float(z["ciPctValue"]) != (90 if r.trial == "NCT00722046" else 95)
        or z["ciNumSides"] != "TWO_SIDED"
    ):
        raise ValueError("Check interval")
    return z


def extract(m, r, j, kind):
    daily = kind == "y"
    mmse = r.trial == GL and not daily
    scale = 100 if daily else int(r.thinking_range)
    tag, c, k = row(m, int(r.dad_row if daily else r.record))
    content = m["title"] + " " + m.get("description", "")
    code = (
        DAD
        if daily
        else re.compile("MMSE" if mmse else "ADAS|assessment scale", re.IGNORECASE)
    )
    if (
        not code.search(content)
        or not re.search(r"\b" + str(scale) + r"\b", content)
        or m.get("paramType") not in ("MEAN", "LEAST_SQUARES_MEAN")
    ):
        raise ValueError("Unexpected scale " + r.trial)
    when = str(r.visit).split()[1]
    if not re.search(r"\bW?" + when + r"\b", m["timeFrame"] + " " + tag):
        raise ValueError("Wrong visit")
    if re.search(r"negatives|except|subgroup", m["title"] + " " + tag, re.IGNORECASE):
        raise ValueError("Subgroup label")
    if (
        r.trial in ("NCT00348140", "NCT00348309", RSG)
        and not daily
        and "full population" not in (m["title"] + tag).lower()
    ):
        raise ValueError("Check APOE grouping")
    aa, av, sa, na, da = member(m, c, k, tag, j)
    bb, bv, sb, nb, db = member(m, c, k, tag, int(r.placebo))
    if da != db or "placebo" not in bb.lower() or "placebo" in aa.lower():
        raise ValueError("Wrong reference or count")
    raw = av - bv
    ref = report(m, r, j, kind)
    param = number(ref.get("paramValue"))
    if param == "" and r.trial not in (GL, "NCT00423085"):
        raise ValueError("No adjusted contrast")
    if r.trial == SAM:
        if (
            tag != "Week 24"
            or "adjusted difference in change"
            not in ref.get("groupDescription", "").lower()
            or param == ""
        ):
            raise ValueError("Final values alone are invalid")
    elif param != "" and abs(param - raw) > 0.16:
        raise ValueError("Check groups and contrast")
    use = raw if param == "" else param
    direction = 1 if daily or mmse else -1
    lo, hi = (number(ref.get("ci" + bound + "Limit")) for bound in ("Lower", "Upper"))
    if lo != "" and not lo <= use <= hi:
        raise ValueError("Bad interval")
    return {
        "title": m["title"],
        "time": m["timeFrame"],
        "label": tag,
        "maximum": scale,
        "sign": direction,
        "active": aa,
        "control": bb,
        "active_n": na,
        "control_n": nb,
        "denominator": da,
        "active_value": av,
        "control_value": bv,
        "active_spread": sa,
        "control_spread": sb,
        "measure": m["paramType"],
        "spread": m["dispersionType"],
        "row_type": "final" if r.trial == SAM else "change",
        "display_difference": raw,
        "adjusted": param,
        "analysis": ref.get("statisticalMethod", ""),
        "level": ref.get("ciPctValue", "") if lo != "" else "",
        "p": ref.get("pValue", "").lstrip("="),
        "low": lo,
        "high": hi,
        "original": use,
        "value": direction * 100 / scale * use,
    }


def panel(folder):
    trials = registry(folder)
    decisions = pd.read_csv(STUDIES, dtype=str, keep_default_na=False)
    first = read(old.FILES[1]).set_index("trial", verify_integrity=True)
    if (
        set(trials) != set(decisions.trial)
        or len(trials) != 12
        or not decisions.trial.is_unique
    ):
        raise ValueError("Review every study")
    done = read(HERE / "comparators" / "panel.csv")
    if done.loc[done.name == "donepezil", "key"].item() != "CHEMBL502":
        raise ValueError("Check parent")
    results = []
    for r in decisions.itertuples():
        orig = first.loc[r.trial]
        t = trials[r.trial]["outcomeMeasuresModule"]["outcomeMeasures"]
        y = t[int(r.assessment) - 1]
        if orig.drug != r.drug or not DAD.search(y["title"]):
            raise ValueError("Changed study")
        if r.trial == SKIP:
            if r.measure or any(
                re.search(r"MMSE|ADAS.Cog", v["title"], re.IGNORECASE) for v in t
            ):
                raise ValueError("Check missing cognitive test")
            continue
        x = t[int(r.measure) - 1]
        if [(z["id"], z["title"]) for z in x["groups"]] != [
            (z["id"], z["title"]) for z in y["groups"]
        ]:
            raise ValueError("Check groups")
        for i, aindex in enumerate(
            [r.active, *([*r.secondary.split("|")] if r.secondary else [])]
        ):
            j = int(aindex)
            pair = {kind: extract(m, r, j, kind) for kind, m in [("x", x), ("y", y)]}
            d = pair["y"]
            is_done = "donepezil" in d["active"].lower()
            role = "primary" if i == 0 else ("donepezil" if is_done else "strength")
            key, drug = (
                ("CHEMBL502", "donepezil") if is_done else (orig.parent, orig.drug)
            )
            if is_done and (r.trial not in (SAM, RSG) or not i):
                raise ValueError("Review comparator role")
            if not i and r.trial not in (VAL, RSG):
                if (
                    d["title"] != orig.measure
                    or d["active"] != orig.active
                    or d["control"] != orig.control
                    or d["label"] != orig.row_label
                ):
                    raise ValueError("No match " + r.trial)
                np.testing.assert_allclose(
                    [d["active_value"], d["control_value"]],
                    [float(orig.active_value), float(orig.control_value)],
                    atol=1e-12,
                )
            results.append(
                dict(
                    trial=r.trial,
                    key=key,
                    drug=drug,
                    x=pair["x"]["value"],
                    y=d["value"],
                    active_id=j,
                    placebo_id=int(r.placebo),
                    role=role,
                    visit=r.visit,
                    registry=orig.registry,
                    **{
                        p + "_" + k: v
                        for p, group in pair.items()
                        for k, v in group.items()
                        if k != "value"
                    },
                )
            )
    pairs = pd.DataFrame(results)
    if pairs.duplicated(
        ["trial", "active_id"]
    ).any() or pairs.role.value_counts().to_dict() != {
        "primary": 11,
        "strength": 10,
        "donepezil": 2,
    }:
        raise ValueError(str(pairs.role.value_counts()))
    return pairs


def query(t):
    # Alternate arms get separate identifiers. One observation per trial enters the primary metric.
    out = t[IDENT].copy()
    out["trial"] = t.trial + "-" + t.active_id.astype(str)
    if (
        not out.trial.is_unique
        or out.key.nunique() != 8
        or not np.isfinite(out.x).all()
    ):
        raise ValueError("Expected 8 drugs")
    return out


def receipt():
    return {
        str(f.relative_to(HERE)): stamp(f)
        for f in [*FILES, OUT / "query.csv", OUT / "training.csv"]
    }


def build(folder, check):
    t = panel(folder)
    q = query(t)
    train = a.panel()[["trial", "key", "drug"]].copy()
    include = ~(
        train.trial.isin(t.trial) | train.key.isin(q.key) | train.drug.isin(q.drug)
    )
    if not include.all():
        raise ValueError("Unexpected repeated intervention")
    publish(OUT / "training.csv", train.assign(included=include), check)
    publish(OUT / "query.csv", q, check)
    publish(OUT / "selection.json", receipt(), check)
    print(t.role.value_counts().to_dict(), q.key.nunique(), len(train))
    if (OUT / "lock.json").is_file():
        publish(OUT / "pairs.csv", t, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    build(**vars(parser.parse_args()))

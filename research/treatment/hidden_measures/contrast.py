"""Verify patient outcomes at the same row, time, unit and two frozen groups."""

import argparse
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal

from scan import norm, read, save, setup

NARROW = "direct measure"
DOMAIN = "separate domain"
PROXY = "other measurement"
SAFETY = "safety only"
SKIP = "set aside"
TIER = {NARROW: 0, DOMAIN: 1, PROXY: 2, SAFETY: 3, SKIP: 4}
ORDER = {
    k: i
    for i, k in enumerate(["PRIMARY", "SECONDARY", "OTHER_PRE_SPECIFIED", "POST_HOC"])
}


def observed(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def defined_n(label, n):
    # Only unambiguous vectors with one entry per posted group. Preserve
    # table-level counts even when a row has its own evaluable participants.
    m = re.search(r"\b[nN]\s*=\s*(\d+(?:\s*[,/]\s*(?:[nN]\s*=\s*)?\d+)+)", label)
    if not m:
        return []
    v = re.findall(r"\d+", m[1])
    if len(v) == n:
        return v
    return []


def side(g, a, position, tag, groups):
    q = a.get(g, {})
    all_n = q.get("participants", "")
    specific = q.get("n_category") or q.get("n_class")
    ns = defined_n(tag, groups)
    parsed = ns[position - 1] if ns else ""
    if specific and parsed and parsed != specific:
        return all_n, specific, "check numbers"
    if parsed and all_n and int(parsed) > int(all_n):
        return all_n, parsed, "check numbers"
    if specific:
        return all_n, specific, "row"
    if parsed:
        return all_n, parsed, "label"
    return all_n, all_n, "table"


def relevant(row, tag, inner):
    n = row["trial"][3:]
    i = int(row["idx"])
    role = row["role"]
    x = norm(tag)

    def match(p):
        return re.search(p, x)

    if role == "safety":
        return inner or n in {"04002674", "02954978"}
    if (
        role
        in {
            "shortness of breath",
            "rated cognition",
            "sleep item",
            "walking event",
            "progression component",
            "daily activity item",
        }
        and tag
    ):
        return inner
    if n in {"01154166", "03896217"}:
        return bool(match("daily living|self care"))
    if n == "02057757":
        return bool(match("breathing|respiratory"))
    if n == "00302211":
        return bool(match("6 mwt|walk"))
    if n == "00600028":
        return bool(match("sgrq"))
    if n == "01965756":
        return x == "week 8"
    if n == "00895895" and not x:
        return True
    if n == "01699685":
        return x.startswith("day 0 ")
    if n == "02064920" and x.startswith("week 16"):
        return False
    if n == "04002674" and i in (6, 7, 8, 9):
        return x in {"moca", "tmt", "adas cog", "adcs adl"}
    if n == "01335464" or n == "01335477":
        return x == "failure"
    if n == "00386100":
        return "overall" in x and "change se" not in x
    if n == "01566695":
        return x != "missing"
    return not (n == "00895895" and "week 24" not in x and x)


def scope(d, r, tag, inner):
    n = r["trial"][3:]
    i = int(r["idx"])
    t = norm(tag)
    role = r["role"]
    if not relevant(r, tag, inner):
        return SKIP, "different row"
    if re.search(
        r"\bbaseline\b|\bpre ind bl\b|\brun in\b|\bscreen(?:ing)?\b", t
    ) and not re.search(
        r"\b(?:from|change|compared|over|after|vs|versus|minus|post)\b", t
    ):
        return SKIP, "initial value"
    if t.startswith("baseline "):
        return SKIP, "initial value"
    if t in {"day 0", "0 hours", "0 hour", "before treatment"}:
        return SKIP, "initial value"
    if role == "safety":
        return SAFETY, "events"
    if n == "01699685":
        return NARROW, "first period only"
    if n == "01473758" and "9n=" in tag:
        return PROXY, "unsplit row counts"
    if n == "01332097":
        return PROXY, "pooled control"
    if n == "02951429":
        return PROXY, "composite"
    if n == "00442689":
        return PROXY, "check units of maximal oxygen uptake"
    if n == "00205777":
        return PROXY, "bone biopsy subset"
    if n == "02958917" and i in (4, 8, 10):
        return NARROW, "lung or respiratory score"
    if n == "00302211":
        return DOMAIN, "improvement category"
    if n == "00708175":
        return DOMAIN, "adult study with ambiguous age field"
    if n == "01979952" and i == 7:
        return NARROW, "exercise"
    if role in {
        "uncertain sequence",
        "withdrawal",
        "progression component",
        "walking event",
        "sleep item",
        "oxygen in sleep",
        "oxygen",
        "perfusion",
        "ventilation",
        "marker",
        "exertion",
        "reactivity",
        "airway reactivity",
    }:
        return PROXY, role
    if n in {
        "02549573",
        "04609904",
        "00914316",
        "01531673",
        "00390806",
        "01464697",
        "01713946",
    }:
        return PROXY, {
            "02549573": "scheduled withholding",
            "04609904": "pooled studies",
            "00914316": "sequential treatment",
            "00895895": "later switch",
            "01531673": "different cohorts",
            "00390806": "sensation rating",
            "01464697": "single-group label",
            "01713946": "test for young people",
            "01545336": "check unit",
            "03051646": "check exercise endpoint",
        }[n]
    if n == "01119950" and i == 19 and int(r["treated"]) <= 2:
        return PROXY, "two dose names conflict"
    if n == "00386100":
        return PROXY, "turnover only"
    if n == "04002674" and i in (6, 7, 8, 9):
        return PROXY, "related dementia and denominator conflict"
    if n == "02986659":
        return NARROW, "first period only"
    if n == "01965756":
        return NARROW, "first period only"
    if n == "00600028":
        return NARROW, "first period only"
    if n in {"01566695", "03896217", "01154166", "00046475", "02057757"} and not (
        n == "02057757" and i == 9
    ):
        return DOMAIN, "subscale or item"
    if n == "03040011":
        return DOMAIN, "return to activity after surgery"
    if role in {"shortness of breath", "rated cognition", "daily activity item"}:
        return DOMAIN, "subscale or item"
    if n == "00312377":
        return DOMAIN, "pulmonary symptom index"
    if n == "00477269" and i == 7:
        return PROXY, "oxygen"
    if "CHILD" in r["ages"].split("|"):
        return DOMAIN, "children eligible"
    if "baseline" == norm(r["time"]):
        return SKIP, "initial value"
    if n == "02064920" and "week 16" in t:
        return SKIP, "after scheduled endpoint"
    if d == "alz" and n == "01564862" and i == 2:
        return DOMAIN, "rated cognition"
    return NARROW, role


def direction(d, r, tag):
    text = norm(r["title"] + " " + tag)
    n = r["trial"][3:]
    i = int(r["idx"])
    if r["role"] == "safety":
        return "event count"
    if n == "04002674":
        return {6: "higher", 7: "lower", 8: "lower", 9: "higher"}.get(i, "")
    if n == "01965756":
        return "higher" if i == 1 else "lower"
    if n == "02986659":
        return "higher"

    # The same words can mean time to worsening, counts or improvement.
    if d == "copd":
        if n in {"01335464", "01335477"}:
            return "lower"
        if n == "01699685":
            return {5: "not ordered", 6: "lower"}.get(i, "higher")
        if n == "01119950":
            return "higher"
        if n == "01439009":
            return "higher"
        if n == "00975195" and i == 14:
            return "higher"
        if n == "02958917":
            return "higher" if i == 4 else "lower"
        if n == "01979952" and i == 7:
            return "higher"
        if n == "00477269" and i == 7:
            return "higher"
        if n == "03221257" and 12 <= i <= 17:
            return "not ordered"
        if n == "00302211":
            return "lower" if "worsen" in norm(tag) else "higher"
        if n == "02688647" and i in [13, 15] and tag:
            return "not ordered"
        if n == "01332097":
            return "not ordered"
        if n == "02057757":
            return "lower"
        if n == "01529112":
            return "lower"
        if n == "05363670":
            return "higher"
        if n == "01473758" or (n == "04030026" and i == 16):
            return "lower"
        if n == "00442689" or "vo2" in text:
            return "higher"
        if n == "01329029" and i == 21:
            return "higher"
        if n == "05964335":
            return "higher" if i == 9 else "lower"
        if n == "01604278" and i == 9:
            return "lower"
        if n == "02915835" or n == "02999178":
            return "lower"
        if n == "00514683" and i == 28:
            return "not ordered"
        if n == "03919799" and i in [25, 26]:
            return "not ordered"
        if n == "01494506":
            return {"improved": "higher", "worsoned": "lower"}.get(
                norm(tag).split()[-1], "not ordered"
            )
        if n == "00517933" and i == 1:
            return "higher"
        if r["role"] == "first period":
            return "lower"
        if r["role"] == "exercise" and not "decline" in text:
            return "higher"
        if "time to" in text and any(
            s in text for s in ["worsening", "deterioration", "exacerbation"]
        ):
            return "higher"
        if "tdi" in text or "transitional dyspnea" in text:
            return "higher"
        if "fibrosis questionnaire" in text or "cfq r" in text:
            return "higher"
        if re.search(
            r"\btlc\b|total lung capacity|total lung volume|residual volume", text
        ):
            return "not ordered"
        if "pef variability" in text:
            return "lower"
        if re.search(
            r"\bpef\b|peak flow|diffusing capacity|diffusion capacity|\bic\b|slow vital|^change.*vital capacity",
            text,
        ):
            return "higher"
        if "cat score" in text:
            return "lower"
        if r["role"] in {"breathing", "breathlessness", "shortness of breath"}:
            return "lower"
    if d == "alz":
        if n == "02461693":
            return "lower" if i == 4 or "false alarm" in text else "higher"
        if n == "00895895":
            return "higher" if i in [6, 14] else "lower"
        if n == "04730635" and i == 2:
            return "not ordered"
        if n == "00777608":
            return "lower"
        if n == "04730635" and i == 1:
            return "higher"
        if n in {
            "00271596",
            "00475501",
            "00265148",
            "00501943",
            "01013870",
            "00699608",
            "01341080",
            "00453921",
            "01280123",
            "00746421",
            "02064920",
            "02079844",
            "00862563",
            "00751023",
            "01988571",
            "00141271",
            "02822573",
            "01700387",
            "04742673",
            "01381718",
            "00455650",
        }:
            return (
                "lower" if (n == "00271596" and i == 7) or n == "00455650" else "higher"
            )
        if n in {
            "02153944",
            "00814658",
            "02974114",
            "00046475",
            "01082965",
            "01564862",
            "01993108",
            "01521117",
            "01059864",
            "03589976",
            "03896217",
            "01154166",
            "04512066",
            "01284959",
        }:
            return "lower"
        if n == "02051452":
            return "higher"
        if n == "00374244":
            return "higher"
        if n == "01464697":
            return "check definition"
        if n == "04066023" or n == "03040011":
            return "higher"
        if r["role"] == "daily activity item":
            return "lower"
        if r["role"] == "rated cognition":
            return "higher"
        if "updrs" in text:
            return "lower"

    if n == "01566695":
        return {"improved": "higher", "worsened": "lower"}.get(norm(tag), "not ordered")
    if r["role"] == "density":
        return "higher"
    if r["role"] == "fracture":
        return "lower"
    if r["role"] in (
        "perfusion",
        "marker",
        "architecture",
        "ventilation",
        "oxygen in sleep",
        "sleep item",
        "uncertain sequence",
        "withdrawal",
    ):
        return "check definition"
    if re.search(r"worsening|deterioration|exacerbation", text):
        if "time to" in text:
            return "higher"
        return "lower"
    if r["role"] == "respiratory event":
        if "score" in text:
            return "check definition"
        return "lower"
    if r["role"] == "rated cognition" and "european" in text:
        return "higher"
    if n == "04066023" or n == "03040011":
        return "higher"
    if r["role"] == "daily activity item":
        return "check definition"
    if (
        re.search(
            "decline|deterioration|impairment|airway resistance|hospitalization|dyspn|distress|shortness|st george|difficulty breathing|borg|time to complete|errors|mistakes",
            text,
        )
        and "tdi" not in text
    ):
        return "lower"
    if re.search(
        "fev|forced expiratory|forced vital|peak expiratory|pefr|tidal volume|minute walk|6 ?mw|walk distance|distance walked|time to exhaustion|exercise tolerance|dlco|inspiratory capacity|oxygen uptake|moca|correct responses|digit span|fluency",
        text,
    ):
        return "higher"
    return "check definition"


def take(a, side):
    return {
        side + k: a.get(key, "")
        for k, key in [
            ("value", "value"),
            ("spread", "spread"),
            ("low", "lower"),
            ("high", "upper"),
        ]
    }


def run(verify):
    site = setup()[0]
    rows = read("frozen.csv")
    bounds = read("pairs.csv.gz")
    inner = {
        (r["trial"], r["idx"], r["section"], r["category"])
        for r in read("nested.csv.gz")
    }
    tables = defaultdict(dict)
    for v in read("values.csv.gz"):
        m = tables[v["trial"], v["idx"]].setdefault(
            (v["class_index"], v["category_index"]), {}
        )
        if v["group"] in m:
            raise ValueError("repeat group")
        m[v["group"]] = v
    allrows = []
    for j, (r, a) in enumerate(zip(rows, bounds, strict=True), 1):
        n = r["trial"]
        i = r["idx"]
        if not all(r[k] == a[k] for k in ["trial", "idx", "key", "title"]):
            raise ValueError(j)
        u, v = a["with_id"], a["without_id"]
        assert u != v
        for (cl, cat), report in (tables[n, i] or {("0", "0"): {}}).items():
            qa, qb = report.get(u, {}), report.get(v, {})
            exemplar = next(iter(report.values()), {})
            if any(
                m["group_title"] != r[key]
                for m, key in [(qa, "with_label"), (qb, "comparison")]
                if m
            ):
                raise ValueError(n)
            tag = " ".join(
                [exemplar.get("class_title", ""), exemplar.get("category", "")]
            ).strip()
            hit = any((n, i, cl, pos) in inner for pos in [cat, "0"])
            group, reason = scope(site, r, tag, hit)
            a1, b1, l1 = side(u, report, int(r["treated"]), tag, int(a["groups"]))
            a2, b2, l2 = side(v, report, int(r["control"]), tag, int(a["groups"]))
            both = all(observed(x) for x in [qa.get("value"), qb.get("value")])
            paired = both and all(observed(x) and int(x) > 0 for x in [b1, b2])
            if not paired:
                group, reason = SKIP, ("no two values" if not both else "no group size")
            elif "check numbers" in [l1, l2] and group in [NARROW, DOMAIN]:
                group, reason = PROXY, "numbers disagree"
            elif (
                re.search(r"\bn\s*=", tag, re.IGNORECASE)
                and "table" in (l1, l2)
                and group in [NARROW, DOMAIN]
            ):
                group, reason = PROXY, "unsplit row counts"
            if not r["unit"] and group != SKIP:
                group, reason = PROXY, "unit missing"
            raw = str(Decimal(qa["value"]) - Decimal(qb["value"])) if both else ""
            units = norm(r["unit"])
            is_count = exemplar.get("estimate") == "COUNT_OF_PARTICIPANTS" or (
                exemplar.get("estimate") == "NUMBER"
                and units in {"participants", "participant", "patients", "subjects"}
            )
            show = ""
            if is_count and paired:
                if float(qa["value"]) > int(b1) or float(qb["value"]) > int(b2):
                    if group in (NARROW, DOMAIN):
                        group, reason = PROXY, "counts above participants"
                else:
                    show = round(
                        100
                        * (float(qa["value"]) / int(b1) - float(qb["value"]) / int(b2)),
                        5,
                    )
            is_event = group == SAFETY and units in {"events", "adverse events"}
            if not is_count and paired and group != SKIP:
                show = raw
            allrows.append(
                dict(
                    pair=j,
                    trial=n,
                    idx=i,
                    key=r["key"],
                    name=r["name"],
                    class_index=cl,
                    category_index=cat,
                    label=tag,
                    drug_id=u,
                    control_id=v,
                    drug_total=a1,
                    control_total=a2,
                    drug_n=b1,
                    control_n=b2,
                    drug_basis=l1,
                    control_basis=l2,
                    **take(qa, "drug_"),
                    **take(qb, "control_"),
                    estimate=exemplar.get("estimate", ""),
                    dispersion=exemplar.get("dispersion", ""),
                    unit=r["unit"],
                    difference=show if group != SKIP else "",
                    difference_unit="percentage points"
                    if is_count
                    else "events"
                    if is_event
                    else r["unit"],
                    better=direction(site, r, tag) if group != SKIP else "",
                    same_row=paired,
                    level=group,
                    reason=reason,
                )
            )
    save("row_pairs.csv.gz", allrows, verify)
    print(site, len(allrows), Counter(x["level"] for x in allrows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

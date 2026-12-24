"""Compare public numeric table cells with registry contrasts and manual source entries."""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from collections import Counter
from decimal import Decimal
from pathlib import Path

from appraise import index
from documents import article_id
from extract import tsv
from registry import HERE, check, digest, read_csv, save_csv


def numbers(node):
    # U+2212 means minus. En dash in a range separates limits.
    x = " ".join(node.itertext()).replace("−", "-")
    return [Decimal(z) for z in re.findall(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)", x)]


def fmt(seq):
    return "|".join(map(str, seq))


def find_table(p, tag):
    hit = [t for t in p.findall(".//table-wrap") if t.get("id") == tag]
    check(len(hit) == 1, f"Table {tag} not unique")
    return hit[0]


def cells(p, tag, row, cols):
    t = find_table(p, tag)
    r = t.findall(".//tr")[row]
    return [numbers(r[i]) for i in cols]


def compare(v, met, kind, serious=None):
    if kind == "effect":
        check(len(v) == 1 and len(v[0]) == 3, "Need estimate and interval")
        target = [Decimal(met[k]) for k in ("reported_value", "ci_lower", "ci_upper")]
        return target, v[0], "equal" if target == v[0] else "different"
    if kind == "rounded":
        check(len(v) == 1, "Single coefficient")
        val = Decimal(met["reported_value"])
        source = v[0][0]
        close = val.quantize(source) == source
        return [val], [source], "rounded" if close else "different"
    check(kind in {"values", "overlap", "parenthetic"} and len(v) == 2, "Need two arms")
    x = [Decimal(met[k]) for k in ("treated", "control")]
    y = [col[int(kind == "parenthetic")] for col in v]
    if kind == "overlap":
        # The same person could have serious and other events of the same type.
        # Compare the paper's all-event count to both possible bounds.
        feasible = True
        for i, k in enumerate(["treated", "control"]):
            check(serious["n_" + k] == met["n_" + k], "Different safety denominators")
            z = Decimal(serious[k])
            feasible &= max(x[i], z) <= y[i] <= min(x[i] + z, Decimal(met["n_" + k]))
        return x, y, "compatible_union" if feasible else "different"
    return x, y, "equal" if x == y else "different"


def run(cache, folder):
    spec = tsv("cells.tsv")
    pmc = {r["study"]: r["pmc"] for r in read_csv(folder / "papers.csv")}
    registry = index(read_csv(folder / "records.csv"))
    supplement = {
        (r["study"], r["endpoint"]): r for r in read_csv(folder / "supplement.csv")
    }
    output = []
    docs = {}
    for entry in spec:
        k, ep = entry["trial"], entry["endpoint"]
        if k not in docs:
            p = ET.parse(cache / (pmc[k] + ".xml")).getroot()
            check(article_id(p) == pmc[k][3:], "Unexpected document")
            docs[k] = p
        doc = docs[k]
        vals = cells(
            doc,
            entry["table"],
            int(entry["row"]),
            [int(u) for u in entry["columns"].split()],
        )
        src = {"registry": registry, "supplement": supplement}[entry["source"]]
        x, y, status = compare(
            vals, src[k, ep], entry["kind"], src.get((k, ep + "_serious"))
        )
        output.append(
            {
                **entry,
                "pmcid": pmc[k],
                "reference": fmt(x),
                "other_source": fmt(y),
                "comparison": status,
                "numeric_digest": digest([fmt(a) for a in vals]),
            }
        )
    save_csv(folder / "cell_checks.csv", output)
    print(Counter((r["source"], r["comparison"]) for r in output))
    check(all(r["comparison"] != "different" for r in output), "Review discrepancies")
    # Check the uncorrected public copy rather than silently fixing its follow-up score.
    point, lo, hi = cells(docs["team_e"], "T2", 3, [4])[0]
    check(
        (point, lo, hi) == (Decimal("50.00"), Decimal("38.82"), Decimal("43.17"))
        and not lo <= point <= hi,
        "Review the updated TEAM-AD manuscript against the publisher",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=HERE / "tables")
    a = p.parse_args()
    run(a.cache, a.tables)

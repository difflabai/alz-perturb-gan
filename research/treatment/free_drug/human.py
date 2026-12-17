"""Do observed totals and study-specific estimates cover our archived gene tests?"""

import argparse
from math import isfinite, nextafter
from urllib.parse import urlparse

from recheck import (
    binding,
    eligible,
    grouped,
    levels,
    local,
    r,
    readings,
    required,
    states,
    write,
)


def scale(v, u, mass):
    v = float(v)
    if not isfinite(v) or v <= 0:
        raise ValueError("concentration")
    if u == "uM":
        return v
    if u == "nM":
        return v / 1000
    mass = float(mass)
    if not isfinite(mass) or mass <= 0:
        raise ValueError("parent mass")
    return v * {"ng/mL": 1, "pg/mL": 0.001, "ug/mL": 1000, "ug/L": 1}[u] / mass


def comparisons(w, v, links):
    k = w["key"]
    kind = w["kind"]
    if kind == "study fraction":
        if w["fraction"]:
            raise ValueError("already estimated")
        return [("study estimate", v, v)]
    if kind in ("upper only", "upper at visit", "other route"):
        if w["fraction"]:
            raise ValueError("no fraction")
        if w["statistic"] == "quantification limit":
            v = nextafter(v, 0)
        return [("upper bound only", 0.0, v)]
    out = []
    if w["fraction"]:
        f = float(w["fraction"])
        if not (0 < f <= 1 and w["source_binding"]):
            raise ValueError("fraction")
        out.append(("reference estimate", v * f, v * f))
    elif kind != "range only":
        raise ValueError("missing fraction")
    for link in links[k]:
        if link["issue"]:
            continue
        out.append((link["material"], v * link["lo"], v * link["hi"]))
    if not out:
        raise ValueError("no sensitivity")
    return out


def evidence():
    rows = local("human.csv")
    for x in r.read("active_parent/studies.csv"):
        if x["name"] == "riociguat":
            rows.append(
                {
                    "key": "CHEMBL2107834",
                    "name": x["name"],
                    "code": x["code"],
                    "group": x["context"],
                    "route": "ORAL",
                    "matrix": "plasma",
                    "n": "",
                    "statistic": "geometric mean peak",
                    "value": x["peak"],
                    "unit": x["units"],
                    "parent_mass": "422.424",
                    "kind": "total with fraction",
                    "fraction": "0.05",
                    "context": "Previous human group record for the same parent.",
                    "source": x["peak_source"],
                    "source_binding": x["binding_source"],
                }
            )
    assert len(r.index(rows, "code")) == 30
    return rows


def thresholds(series):
    high = min((a for a, _, _ in r.select_intervals(series)), default=None)
    return high


def run(check):
    current, data = r.inputs()
    links = grouped(binding(current))
    series = levels()
    forms = r.index(x for x in r.read("extended/enrolled.csv") if x["listing"])
    routes = {(x["key"], x["route"]) for x in r.read("extended/products.csv")}
    leads = grouped(x for x in r.read("parent_levels/leads.csv") if x["exact"] == "1")
    audit = []
    observations = []
    for w in evidence():
        k = w["key"]
        if k not in current:
            continue
        if current[k]["gap"] == "material" or w["name"] != current[k]["name"]:
            raise ValueError("unverified")
        if ((k, w["route"]) in routes) != (w["kind"] != "other route"):
            raise ValueError("route " + str((k, w["route"])))
        if w["matrix"] not in ("serum", "plasma"):
            raise ValueError("matrix")
        for field in ("source", "source_binding"):
            url = urlparse(w[field])
            if (w[field] or field == "source") and (
                url.scheme != "https" or not url.hostname
            ):
                raise ValueError("URL")
        if w["parent_mass"]:
            masses = {
                float(e["mass"])
                for e in leads[k]
                if e["analyte_key"] == forms[k]["inchikey"] and e["mass"]
            }
            if float(w["parent_mass"]) not in masses:
                raise ValueError("mass " + str((k, masses)))
        total = scale(w["value"], w["unit"], w["parent_mass"])
        for which, a, b in comparisons(w, total, links):
            core = {
                "key": k,
                "name": w["name"],
                "code": w["code"],
                "kind": w["kind"],
                "basis": which,
                "route": w["route"],
                "matrix": w["matrix"],
                "total_uM": None if w["kind"] == "study fraction" else total,
                "low_free_uM": a,
                "high_free_uM": b,
            }
            if not 0 <= a <= b <= total:
                raise ValueError("bounds")
            best = required(series[k], b)
            stat = dict(
                **core,
                plate_min=best[0],
                best_high=best[1],
                best_low=best[2],
                first_reading=min(series[k], default=None),
            )
            for view in r.VIEWS:
                panel = data[view, k]
                first = thresholds(panel)
                block = readings(panel, view, a, b)
                stat[view + "_first_pair"] = first
                stat[view + "_fraction_needed"] = (
                    first / total if first and core["total_uM"] is not None else None
                )
                at = [x for x in block if x["high"] is not None]
                stat[view + "_pairs"] = len(at)
                stat[view + "_everywhere"] = len(at) == len(block)
                stat[view + "_direct"] = states(block, "direct")
                stat[view + "_particle"] = states(block, "particle")
                stat[view + "_passes"] = eligible(block, "agree")
                observations.extend(dict(**core, **z) for z in block)
            audit.append(stat)
    write("groups.csv", audit, check)
    write("group_pairs.csv", observations, check)
    print(
        r.STUDY,
        len(audit),
        len(observations),
        "comparisons of recorded group and visit data",
    )
    for row in audit:
        if row["profile_pairs"] and not row["basis"].startswith("DTX"):
            print(
                row["code"],
                row["name"],
                row["basis"],
                row["profile_direct"],
                row["wells_direct"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)

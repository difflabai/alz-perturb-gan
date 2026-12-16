"""Post-result checks on same-level experiments and explicitly sourced human levels."""

from collections import defaultdict

from match import BASE, STUDY, e


def point(k, a, context, total, units, free, mass, relation, source, binding, limit):
    total_uM = total / mass if units == "ng/mL" else total
    return {
        "key": k,
        "study": a,
        "context": context,
        "total": total,
        "units": units,
        "mass": mass,
        "unbound_fraction": free,
        "relation": relation,
        "estimated_free_uM": round(total_uM * free, 9),
        "source": source,
        "binding_source": binding,
        "caution": limit,
    }


def studies():
    if STUDY == "copd":
        url = "https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid=cd86ee78-2781-468b-930c-3c4677bcc092"
        return [
            point(
                "CHEMBL98",
                "Vorinostat label 12.3",
                "Fed steady-state mean total serum peak",
                1.2,
                "µM",
                0.29,
                "",
                "estimate",
                url,
                url,
                "Approximately 71% bound in vitro at concentrations above this mean peak. No measured free airway concentration.",
            )
        ]
    if STUDY == "osteo":
        url = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=24e821aa-85b8-4f5a-aa13-83ff132952ca"
        return [
            point(
                "CHEMBL893",
                "Dicloxacillin sodium label",
                "Serum peak for oral product. "
                + edge
                + " of range. Parent mass assumed.",
                v,
                "ng/mL",
                0.021,
                470.33,
                "estimate",
                url,
                url,
                "Uses central binding value of 97.9%. Product and serum measurement may differ from the screened form. No free bone measurement.",
            )
            for edge, v in [("Low", 10000), ("High", 17000)]
        ]
    return [
        point(
            "CHEMBL1129",
            "TPU-TAS-102-102 Table 14",
            f"Cycle {cycle} day {day} mean peak. {n} people. Oral combination with tipiracil.",
            v,
            "ng/mL",
            0.04,
            296.20,
            "less than",
            "https://www.accessdata.fda.gov/drugsatfda_docs/nda/2015/207981Orig1s000ClinPharmR.pdf#page=26",
            "https://www.dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=f5beed22-d71d-4c0d-8dca-2c7317d65d85&type=display",
            "More than 96% bound. Illustrative group-mean ceiling with tipiracil. Not a single-agent or brain measurement. Repeated cycles overlap.",
        )
        for cycle, day, n, v in [
            (1, 1, 19, 2381.21),
            (1, 12, 34, 4857.06),
            (2, 12, 25, 5458.00),
            (3, 12, 9, 5296.67),
        ]
    ]


def extra(check):
    sources = studies()
    by_key = e.index(e.rows("parent_levels/current.csv"))
    for x in sources:
        u = by_key[x["key"]]
        x["name"] = u["name"]
        x["prior_min_uM"] = u["free_peak_min_uM"]
        x["prior_max_uM"] = u["free_peak_max_uM"]
    e.save(BASE / "blood.csv", sources, check)
    curves = e.rows(BASE / "curves.csv")
    chart = []
    if STUDY == "copd":
        signals = e.rows(BASE / "signals.csv")

        def effective(name, aid):
            (entry,) = [
                s
                for s in signals
                if s["name"] == name and int(s["aid"]) == aid and s["call"] == "Active"
            ]
            if entry["qualifier"] != "=":
                raise ValueError("censored")
            return e.number(entry["ac50_or_ac35_uM"])

        checkfold = defaultdict(list)
        for r in curves:
            if r["aid"] == "1224863" and r["source_call"] == "Active":
                checkfold[
                    (r["key"], r["name"], r["sid"], e.number(r["nominal_uM"]))
                ].append(r)
        pairs = []
        for (k, name, sid, x), g in sorted(checkfold.items()):
            if len({i["run"] for i in g}) != len(g):
                raise ValueError("not matched")
            both = len(g) == 2 and min(e.number(v["value"]) for v in g) >= 8
            healthy = both and all(
                v["viability"] and e.number(v["viability"]) >= 80 for v in g
            )
            pairs.append(
                {
                    "key": k,
                    "name": name,
                    "sid": sid,
                    "nominal_uM": x,
                    "readings": len(g),
                    "both_eight": int(both),
                    "both_health": int(healthy),
                    "minimum_change": min(e.number(r["value"]) for r in g),
                    "lowest_viability": min(
                        (e.number(r["viability"]) for r in g if r["viability"]),
                        default="",
                    ),
                }
            )
        e.save(BASE / "paired_production.csv", pairs, check)
        level = min(
            r["nominal_uM"]
            for r in pairs
            if r["key"] == "CHEMBL98" and r["both_health"]
        )
        for label, y in [
            ("Blood estimate", sources[0]["estimated_free_uM"]),
            ("Airway cells", effective("vorinostat", 743267)),
            ("Protein signal", level),
            ("Rat cells", effective("vorinostat", 743402)),
        ]:
            chart.append({"what": label, "level_uM": y})
    if STUDY == "osteo":
        matched = defaultdict(dict)
        for r in curves:
            if r["key"] != "CHEMBL58":
                continue
            if r["aid"] not in ("624132", "624134"):
                continue
            k = (r["cid"], r["sid"], e.number(r["nominal_uM"]))
            if r["aid"] in matched[k]:
                raise ValueError(k)
            matched[k][r["aid"]] = -e.number(r["value"])
        for (cid, sid, x), pair in sorted(matched.items()):
            chart.append(
                {
                    "cid": cid,
                    "sid": sid,
                    "level_uM": x,
                    "reporter_drop": pair.get("624132", ""),
                    "cell_energy_drop": pair.get("624134", ""),
                }
            )
    if STUDY == "alz":
        neuronal = e.index(
            r for r in e.rows("cell_checks/cells.csv") if r["panel"] == "Amyloid"
        )
        for r in e.rows(BASE / "results.csv"):
            if (
                r["panel"] != "translation"
                or r["pool"] != "exact"
                or r["outcome"] != "pass"
            ):
                continue
            q = neuronal[r["key"]]
            if r["registered_key"] != q["inchikey"] or e.number(
                r["level_uM"]
            ) != e.number(q["dose_uM"]):
                raise ValueError("identity or level")
            chart.append(
                {
                    "key": r["key"],
                    "name": r["name"],
                    "level_uM": r["level_uM"],
                    "ab42_pct": 100 * e.number(q["amyloid"]),
                    "cells_pct": 100 * e.number(q["retained"]),
                    "ratio_pct": 100 * e.number(q["ratio"]),
                    "prior_check": q["outcome"],
                }
            )
        chart.sort(key=lambda x: x["name"])
    if not chart:
        raise ValueError("no chart")
    e.save(BASE / "chart.csv", chart, check)
    return chart


if __name__ == "__main__":
    extra(e.checkarg())

"""Keep the total fixed, vary the unbound fraction, and replay both assays."""

import argparse
import sys
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "active_parent"))
import compare as old

r = old.r
STUDY = r.STUDY
DIRECT = "direct"
PG = "particle"
BOTH = "agree"
CODES = (DIRECT, PG, BOTH)
VERIFY = "Verify exposure"
ANY = "At least one"
ALL = "All"
NONE = "None"
UNLINKED = "No estimate"
ARCHIVE = {"copd": 529, "osteo": 329, "alz": 193}


def write(name, rows, check, fields=None):
    r.lab.emit(str(HERE / name), rows, check, fields)


def local(name):
    return r.read(str(HERE / name))


def grouped(rows):
    g = defaultdict(list)
    for row in rows:
        g[row["key"]].append(row)
    return g


def triple(s):
    values = list(map(float, s.split(",")))
    if len(values) == 1:
        values *= 3
    if len(values) != 3 or not (0 <= values[1] <= values[0] <= values[2] <= 1):
        raise ValueError("fraction or interval")
    return tuple(values)


def binding(current):
    raw = local("binding.csv")
    if len(r.index(raw, "dtxsid")) != 304 or len(grouped(raw)) != 292:
        raise ValueError("check source matching")
    enrol = r.index(x for x in r.read("extended/enrolled.csv") if x["listing"])
    if enrol.keys() != current.keys() or len(current) != ARCHIVE[STUDY]:
        raise ValueError("enrolment")
    links = []
    for x in raw:
        k = x["key"]
        active = STUDY in x["studies"].split("|")
        held = STUDY in x["held"].split("|")
        if (k in current) != (active or held) or active and held:
            raise ValueError("crosswalk")
        if k not in current:
            continue
        if (
            held != (current[k]["gap"] == "material")
            or x["name"] != current[k]["name"]
            or x["inchikey"] != enrol[k]["inchikey"]
        ):
            raise ValueError("identity")
        point, lo, hi = triple(x["value"])
        issue = "disputed identity" if held else "zero estimate" if lo <= 0 else ""
        if x["match"] == "exact":
            if x["source_key"] != x["inchikey"]:
                raise ValueError("structure")
        elif x["match"] != "salt or hydrate":
            raise ValueError("unverified form")
        links.append(
            {
                "key": k,
                "name": x["name"],
                "material": x["dtxsid"],
                "match": x["match"],
                "source": x["reference"],
                "point": point,
                "lo": lo,
                "hi": hi,
                "issue": issue,
            }
        )
    return links


def states(entries, mode):
    return "|".join(q for q in r.ORDER if q in {e[mode] for e in entries})


def quantify(flags):
    return UNLINKED if not flags else ALL if all(flags) else ANY if any(flags) else NONE


def abundance(records, test):
    return quantify([test(rec) for rec in records])


def eligible(rows, code):
    return abundance(rows, lambda z: z[code] == r.POSSIBLE)


def readings(series, view, lo, hi):
    if not (0 <= lo <= hi < float("inf")):
        raise ValueError("concentration")
    result = []
    for block in old.recorded(series, lo, hi):
        h, l = block["high"], block["low"]
        detail = {}
        for side, dose in [("high", h), ("low", l)]:
            level = series.get(dose)
            for name in (
                "growth",
                "plates",
                "direct",
                "particle",
                "repeated",
                "repeated_pg",
            ):
                detail[side + "_" + name] = getattr(level, name) if level else None
        result.append(dict(view=view, lo_uM=lo, hi_uM=hi, **block, **detail))
    return result


def replay(current, data, links):
    refs = grouped(
        row for row in r.read("media_limits/sources.csv") if row["active"] == "1"
    )
    groups = grouped(links)
    audit = []
    runs = []
    results = []
    for k, row in sorted(current.items()):
        records = refs.get(k, [])
        tag = {"key": k, "name": row["name"], "earlier": row["result"]}
        obs = []
        for link in groups.get(k, []):
            for t in records or [None]:
                source = t["reference"] if t else ""
                issue = link["issue"]
                if not issue:
                    if not t:
                        issue = "no matching total"
                    elif source != row["reference"]:
                        issue = "source changed"
                    elif source == "measured free":
                        issue = "free measured directly"
                    elif row["name"] == "topotecan":
                        issue = "total includes two forms"
                descriptor = dict(
                    **tag,
                    material=link["material"],
                    match=link["match"],
                    binding=link["source"],
                    reference=source,
                    record=t["record"] if t else "",
                    excluded=issue,
                )
                audit.append(descriptor)
                if issue:
                    continue
                if t["name"] != row["name"] or row["gap"] == "material":
                    raise ValueError("bad link")
                tlo, thi = float(t["total_min_uM"]), float(t["total_max_uM"])
                baseline = float(t["free_min_uM"]), float(t["free_max_uM"])
                proposed = tlo * link["lo"], thi * link["hi"]
                if not (
                    0 < tlo <= thi
                    and 0 <= baseline[0] <= baseline[1] <= thi
                    and 0 < proposed[0] <= proposed[1] <= thi
                ):
                    raise ValueError("units")
                for view in r.VIEWS:
                    for version, (a, b) in [("earlier", baseline), ("other", proposed)]:
                        for piece in readings(data[view, k], view, a, b):
                            item = dict(
                                **descriptor,
                                analysis=version,
                                total_lo=tlo,
                                total_hi=thi,
                                **piece,
                            )
                            runs.append(item)
                            obs.append(item)
        meta = dict(
            **tag,
            connections=len(groups[k]),
            usable=len({e["material"] for e in obs}),
            exact=len({e["material"] for e in obs if e["match"] == "exact"}),
        )
        for view in r.VIEWS:
            selections = {}
            for label in ("earlier", "other"):
                samples = [
                    e for e in obs if e["view"] == view and e["analysis"] == label
                ]
                prefix = view + "_" + label + "_"
                meta[prefix + "pair"] = abundance(
                    samples, lambda y: y["high"] is not None
                )
                meta[prefix + "gene"] = abundance(
                    samples,
                    lambda y: (
                        y["high"] is not None and y["high_direct"] and y["low_direct"]
                    ),
                )
                meta[prefix + "pg_gene"] = abundance(
                    samples,
                    lambda y: (
                        y["high"] is not None
                        and y["high_particle"]
                        and y["low_particle"]
                    ),
                )
                for key in CODES:
                    meta[prefix + key] = states(samples, key)
                    meta[prefix + key + "_passes"] = eligible(samples, key)
                selections[label] = {
                    (y["material"], y["record"], y["high"], y["low"]) for y in samples
                }
            meta[view + "_changed"] = (
                bool(obs) and selections["earlier"] != selections["other"]
            )
        results.append(meta)
    return results, audit, runs


def required(series, budget):
    """Revisit the exact two-level selection for each threshold ≤ budget."""
    if budget is None:
        return None
    if not isfinite(budget) or budget < 0:
        raise ValueError("limit")
    eligible = sorted(t for t in series if t <= budget)
    choice = (4, None, None)
    for price in eligible:
        if price <= 0 or series[price] < 1:
            raise ValueError("missing plate")
        lower = max((x for x in eligible if 2 * x <= price), default=None)
        low = 2 if lower is None else int(series[lower] == 1)
        need = int(series[price] == 1) + low
        if need < choice[0]:
            choice = (need, price, lower)
    return choice


def contrasts(current):
    rows = r.read("borrow_cells/methods.csv")
    names = {
        a["method"]: a["drugs"].split("|") for a in rows if a["pool"] == "Original"
    }
    pg = "ParticleGAN • with • "
    questions = [("regression", "With THP-1", "Without THP-1")]
    for seed in ["22", "251"]:
        questions.extend(
            [
                ("search_" + seed, pg + seed, "ParticleGAN • without • " + seed),
                ("swap_" + seed, pg + seed, "Measured swap • with • " + seed),
            ]
        )
    focus = defaultdict(list)
    for label, first, second in questions:
        x, y = set(names[first]), set(names[second])
        assert len(x) == len(y) == 10
        for k in x ^ y:
            if current[k]["result"] != r.MISS:
                focus[k].append(label)
    assert len(focus) == {"copd": 6, "osteo": 18, "alz": 22}[STUDY]
    return focus


def levels():
    series = defaultdict(dict)
    for row in r.read("equal_repeats/levels.csv.gz"):
        key = row["key"]
        val = float(row["pert_dose"])
        if val in series[key]:
            raise ValueError("duplicate level")
        series[key][val] = int(row["n"])
    return series


def gaps(current, links, data):
    out = []
    focus = contrasts(current)
    offers = grouped(links)
    costs = r.index(r.read("equal_repeats/testing.csv"))
    plates = levels()
    for k, row in sorted(current.items()):
        cost = costs[k]
        if cost["result"] != row["result"]:
            raise ValueError("decision")
        if row["result"] != r.GAP or cost["coverage"] != VERIFY:
            continue
        if row["gap"] == "material" or float(row["free_peak_min_uM"] or "0") > 0:
            raise ValueError(k)
        cap = float(row["free_peak_max_uM"]) if row["free_peak_max_uM"] else None
        budget = required(plates[k], cap)
        need, high, low = budget if budget else (None, None, None)
        series = plates[k]
        # Even in the absence of a blood estimate the assay stops at 10 µM.
        # Minimize over EVERY possible limit, without calling 10 µM achievable.
        assert series and max(series) <= 10
        assert series.keys() == data["wells", k].keys()
        relaxed = 10.0 if cap is None else min(10.0, cap)
        floor, top, bottom = required(series, relaxed)
        mark = {}
        for view in r.VIEWS:
            panel = data[view, k]
            all_pairs = [
                z for z in readings(panel, view, 0, relaxed) if z["high"] is not None
            ]
            mark[view + "_pairs"] = len(all_pairs)
            repeated = [
                z
                for z in all_pairs
                if min(series.get(z["high"], 0), series.get(z["low"], 0)) >= 2
            ]
            if view == "wells" and bool(repeated) != (floor == 0):
                raise ValueError("different series")
            mark[view + "_repeated"] = len(repeated)
            for code in CODES:
                mark[view + "_" + code] = states(all_pairs, code)
                mark[view + "_" + code + "_passes"] = eligible(all_pairs, code)
                mark[view + "_" + code + "_repeated"] = states(repeated, code)
        out.append(
            {
                "key": k,
                "name": row["name"],
                "reference": row["reference"],
                "earlier_max_uM": cap,
                "binding": "|".join(x["material"] for x in offers[k] if not x["issue"]),
                "earlier_levels": len(plates[k]),
                "lowest": min(plates[k], default=None),
                "minimum_readings": need,
                "best_high": high,
                "best_low": low,
                "comparison": "|".join(focus.get(k, [])),
                "limit_source": "earlier upper"
                if cap is not None
                else "full lab range only",
                "floor_readings": floor,
                "floor_example_high": top,
                "floor_example_low": bottom,
                **mark,
            }
        )
    assert len(out) == {"copd": 85, "osteo": 39, "alz": 28}[STUDY]
    return out


def run(check):
    current, data = r.inputs()
    links = binding(current)
    scores, audit, runs = replay(current, data, links)
    work = gaps(current, links, data)
    for name, table in [
        ("linked.csv", links),
        ("sources.csv", audit),
        ("panels.csv.gz", runs),
        ("drugs.csv", scores),
        ("gaps.csv", work),
    ]:
        write(name, table, check)
    print(
        STUDY,
        len(scores),
        "comparisons",
        len(links),
        "records",
        sum(x["usable"] > 0 for x in scores),
        "replayed",
    )
    print(
        "Minimum additional plate readings in open exposure cases",
        dict(Counter(x["minimum_readings"] for x in work)),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--check", action="store_true")
    run(a.parse_args().check)

"""Pair blood observations with their own total levels. Never join different studies."""

import argparse
import hashlib
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "exposure_gaps"))
import exposure

review, resolve, audit = exposure.review, exposure.resolve, exposure.lab
MISSING = resolve.UNKNOWN
FAIL = resolve.FAIL
PAIR = resolve.PAIR
GRID = (0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1)


def verify():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input {name}")


def save(name, rows, check, columns=None):
    data = audit.dump(rows, columns)
    file = HERE / name
    if check:
        if file.read_text() != data:
            raise ValueError(f"Stale {name}")
    else:
        file.write_text(data)


@dataclass(frozen=True)
class Blood:
    source: str
    label: str
    free_low: float
    free_high: float
    total_low: float
    total_high: float
    active: bool

    def __post_init__(self):
        if not (
            0 <= self.free_low <= self.free_high <= self.total_high
            and self.free_low <= self.total_low <= self.total_high
            and 0 < self.total_low
            and math.isfinite(self.total_high)
        ):
            raise ValueError(f"Invalid limits {self}")

    def mix(self, d):
        if not 0 <= d <= 1:
            raise ValueError("Check binding assumption")
        return (
            (1 - d) * self.free_low + d * self.total_low,
            (1 - d) * self.free_high + d * self.total_high,
        )


def index():
    cohort, _, base = resolve.inputs()
    latest = exposure.index(ROOT / "exposure_gaps/current.csv")
    if latest.keys() != cohort.keys():
        raise ValueError("Changed cohort")
    refs = defaultdict(list)
    totals = {}
    for key, obs in cohort.items():
        for i, label in enumerate(resolve.OLD, 1):
            if obs[f"peak_{i}"]:
                t = float(obs[f"total_{i}"])
                totals[key, label, str(i)] = (t, t)
    for source, file, valid in [
        (resolve.RECHECK, "identity", ("accept", "True")),
        (resolve.ONCO, "products", ("status", "accept")),
    ]:
        for r in audit.read(ROOT / f"bounds/{file}.csv"):
            if r[valid[0]] == valid[1]:
                t = float(r["total_uM"])
                totals[r["key"], source, r["row"]] = (t, t)
    for i, r in enumerate(audit.read(ROOT / "bounds/clinical.csv"), 2):
        unit = {"uM": 1, "ng/mL": 1 / float(r["parent_MW"])}[r["peak_units"]]
        totals[r["key"], resolve.REPORT, str(i)] = (
            unit * float(r["peak_low"]),
            unit * float(r["peak_high"]),
        )
    for k, records in base.items():
        for source, label, low, high, active in records:
            refs[k].append(
                Blood(source, label, low, high, *totals[k, source, label], active)
            )
    for r in audit.read(ROOT / "clinical_levels/sources.csv"):
        source, label, low, high, active = review.exposure(r)
        t = (
            float(r["peak"])
            * {
                "uM": 1,
                "mg/L": 1000 / float(r["mw"]),
                "ug/mL": 1000 / float(r["mw"]),
                "ng/mL": 1 / float(r["mw"]),
            }[r["units"]]
        )
        refs[r["key"]].append(Blood(source, label, low, high, t, t, active))
    for r in audit.read(ROOT / "exposure_gaps/thresholds.csv"):
        t = float(r["total_uM"])
        refs[r["key"]].append(
            Blood(
                r["basis"],
                r["source_id"],
                float(r["free_min_uM"]),
                float(r["free_max_uM"]),
                t,
                t,
                True,
            )
        )
    for k, r in latest.items():
        if cohort[k]["name"] != r["name"]:
            raise ValueError("Changed identity")
        selected = [v for v in refs[k] if v.active]
        if not selected:
            if refs[k] or r["reference"] != "none" or r["result"] != MISSING:
                raise ValueError("Missing source")
        elif (
            {v.source for v in selected} != {r["reference"]}
            or not math.isclose(
                min(v.free_low for v in selected),
                float(r["free_peak_min_uM"]),
                rel_tol=1e-12,
            )
            or not math.isclose(
                max(v.free_high for v in selected),
                float(r["free_peak_max_uM"]),
                rel_tol=1e-12,
            )
        ):
            raise ValueError(f"Changed exposure {k}")
        if len({(v.source, v.label) for v in refs[k]}) != len(refs[k]):
            raise ValueError("Duplicate reference")
    if refs.keys() != cohort.keys():
        raise ValueError("Unrecognized reference")
    return cohort, latest, refs


def pair_at(steps):
    return next((s[0] for s in steps if s[2]), None)


def explain(peak, pair, sources, prior):
    if prior != MISSING:
        return "previously assessed"
    if pair is None:
        return "need more levels"
    if not sources:
        return "need a blood study"
    if pair > max(p.total_high for p in sources):
        return "above total"
    if pair <= peak:
        return "some estimates already cover two"
    return "binding could admit two"


def possible(steps, refs, d=None):
    # A union of source-specific intervals, never a cross-study interpolation.
    if not refs:
        return list(steps) if d is None else []
    selected = {}
    for b in refs:
        a, z = (b.free_low, b.total_high) if d is None else b.mix(d)
        for entry in resolve.span(steps, a, z):
            selected[entry[0]] = entry
    return [selected[t] for t in sorted(selected)]


def intersects(a, z, start, end):
    # A closed blood range and a left-closed, right-open level window.
    return a < end and z >= start


def weight(target, free, total):
    if target <= free:
        return 0
    if target > total:
        return ""
    return (target - free) / (total - free)


def detail(source, lower, upper):
    if not intersects(source.free_low, source.total_high, lower, upper):
        raise ValueError("No window")
    # First point of possible overlap and first point entirely above the window.
    return {
        "d_min_inclusive": weight(lower, source.free_high, source.total_high),
        "d_max_exclusive": weight(upper, source.free_low, source.total_low),
        "already_possible": int(
            intersects(source.free_low, source.free_high, lower, upper)
        ),
        "at_total": int(intersects(source.total_low, source.total_high, lower, upper)),
    }


def summary_for(rows, pg):
    return review.join([x[3] for x in rows]), review.join([pg[x[0]] for x in rows])


def check_pairs(rows):
    calls = {x[3] for x in rows if x[2]}
    if audit.PASS in calls:
        return "both checks possible"
    if audit.GAP in calls:
        return "growth missing"
    if audit.WARN in calls:
        return "growth warning"
    if audit.RNA in calls:
        return "gene change fell short"
    if calls:
        raise ValueError("Unknown call")
    return "no pair"


def wrapper(data):
    steps = audit.windows(data)
    pg = {
        d: call
        for d, _, _, call in audit.windows([dict(x, outcome=x["pg"]) for x in data])
    }
    return steps, pg


def analyze():
    cohort, latest, refs = index()
    measured = resolve.profiles()
    plates = {
        (r["key"], float(r["level_uM"])): int(r["passing_plates"])
        for r in audit.read(ROOT / "quality/levels.csv")
    }
    summary, links, scan, flags = [], [], [], []
    for k, r in latest.items():
        ident = {"name": r["name"], "key": k, "original": r["result"]}
        active = [v for v in refs[k] if v.active]
        other = [v for v in refs[k] if not v.active]
        steps, pg = wrapper(measured[k])
        starts = [s[0] for s in steps] + [math.inf]
        ends = dict(zip(starts[:-1], starts[1:]))
        target = pair_at(steps)
        peak = float(r["free_peak_max_uM"]) if active else None
        baseline = possible(steps, active, 0)
        if active:
            check = {s[3] for s in baseline}
            if not check <= set(r["test_result"].split(" | ")):
                raise ValueError(f"Original mismatch {k}")
            if r["result"] == resolve.MISS and not check <= FAIL:
                raise ValueError("Lost earlier miss")
        full = possible(steps, active)
        tag = explain(peak, target, active, r["result"])
        direct, particle = summary_for(full, pg)
        secondary = possible(steps, other) if other else []
        before = [p for p in full if p[2]]
        answered = bool(before)
        profile_view = [(*row[:3], pg[row[0]]) for row in full]
        best = check_pairs(full)
        if (best != "no pair") != answered:
            raise ValueError("Pair logic")
        refs_name = r["reference"]
        # Drop even the ordering assumption. With no constraint on exposure,
        # a different limit can still select only a pre-existing level window.
        unconstrained = check_pairs(steps)
        no_limit = [w for w in steps if w[3] in {audit.PASS, audit.GAP}]
        first_high = min((v[0] for v in no_limit), default=None)
        highest_total = max((b.total_high for b in active), default=None)
        summary.append(
            {
                **ident,
                "gap": r["gap"],
                "reference": refs_name,
                "question": tag,
                "first_pair_uM": target or "",
                "free_peak_max_uM": peak,
                "total_peak_max_uM": max((p.total_high for p in active), default=None),
                "scope": "free through total" if active else "any ceiling",
                "any_ceiling": unconstrained,
                "any_ceiling_particle": check_pairs(
                    [(*row[:3], pg[row[0]]) for row in steps]
                ),
                "first_clear_or_unknown_growth_uM": first_high,
                "required_over_total": (
                    first_high / highest_total if first_high and highest_total else None
                ),
                "any_ceiling_genes": int(
                    any(v[3] != audit.RNA and v[2] is not None for v in steps)
                ),
                "windows_with_pair": len(before),
                "two_plates_at_both": int(
                    any(
                        min(plates[k, h["dose"]], plates[k, l["dose"]]) >= 2
                        for _, h, l, _ in before
                    )
                )
                if answered
                else "",
                "best_possible": best,
                "best_particle": check_pairs(profile_view),
                "possible_results": direct,
                "possible_particle": particle,
                "other_source_results": summary_for(secondary, pg)[0],
                "other_source_particle": summary_for(secondary, pg)[1],
            }
        )
        for v in refs[k]:
            source = {
                **ident,
                "reference": v.source,
                "record": v.label,
                "active": int(v.active),
                "free_min_uM": v.free_low,
                "free_max_uM": v.free_high,
                "total_min_uM": v.total_low,
                "total_max_uM": v.total_high,
            }
            rows = possible(steps, [v])
            a, b = summary_for(rows, pg)
            links.append(
                {
                    **source,
                    "pair_min_d": weight(target, v.free_high, v.total_high)
                    if target
                    else "",
                    "pair_all_d_from": weight(target, v.free_low, v.total_low)
                    if target
                    else "",
                    "direct": a,
                    "particle": b,
                }
            )
            for start, h, l, res in rows:
                alt = pg[start]
                if not {res, alt} & {audit.PASS, audit.GAP}:
                    continue
                upper = ends[start]
                flags.append(
                    {
                        **source,
                        "start_inclusive_uM": start,
                        "end_exclusive_uM": upper if math.isfinite(upper) else "",
                        "low_uM": l["dose"],
                        "direct": res,
                        "particle": alt,
                        **detail(v, start, upper),
                        "lower_plates": plates[k, l["dose"]],
                        "higher_plates": plates[k, h["dose"]],
                        "lower_meeting_gene_target": l["passing"],
                        "lower_profiles": l["records"],
                        "higher_meeting_gene_target": h["passing"],
                        "higher_profiles": h["records"],
                        "lower_growth_level": l["anchor"],
                        "higher_growth_level": h["anchor"],
                    }
                )
        if not active:
            continue
        for d in GRID:
            rows = possible(steps, active, d)
            direct, particle = summary_for(rows, pg)
            scan.append(
                {
                    **ident,
                    "question": tag,
                    "d": d,
                    "some_pair": int(any(w[2] is not None for w in rows)),
                    "always_pair": int(all(w[2] is not None for w in rows)),
                    "direct": direct,
                    "particle": particle,
                    "any_clear": int(any(w[-1] == audit.PASS for w in rows)),
                    "all_clear": int(all(w[-1] == audit.PASS for w in rows)),
                    "some_both_methods": int(
                        any(w[-1] == pg[w[0]] == audit.PASS for w in rows)
                    ),
                    "always_both_methods": int(
                        all(w[-1] == pg[w[0]] == audit.PASS for w in rows)
                    ),
                    "any_particle": int(any(pg[w[0]] == audit.PASS for w in rows)),
                }
            )
    return summary, links, scan, flags


def run(check):
    verify()
    results, refs, scenarios, flags = analyze()
    for file, data in [
        ("limits", results),
        ("sources", refs),
        ("dilution", scenarios),
        ("review", flags),
    ]:
        save(file + ".csv", data, check)
    print(Counter(p["question"] for p in results))
    print(
        Counter(
            p["best_possible"]
            for p in results
            if p["question"] == "binding could admit two"
        )
    )
    print(
        Counter(
            p["best_particle"]
            for p in results
            if p["question"] == "binding could admit two"
        )
    )
    for d in GRID:
        q = [v for v in scenarios if v["d"] == d and v["original"] == MISSING]
        print(
            d,
            *(
                sum(v[f] for v in q)
                for f in ("some_pair", "always_pair", "any_clear", "any_particle")
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)

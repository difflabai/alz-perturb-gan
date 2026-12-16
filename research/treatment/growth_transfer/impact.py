"""Translate the independent laboratory data into the existing open comparisons."""

import argparse
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

from locked import verify_freeze
from results_io import output, read

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "growth_panels"))
import panels

SITE = panels.SITE
SIGNAL = {"copd": "A549", "osteo": "THP1", "alz": None}[SITE]


def samples(data, mode):
    result = defaultdict(lambda: defaultdict(list))
    for v in data.to_dict("records"):
        if v["identity"] != "exact" or v["control"] != mode or v["n"] < 100:
            continue
        line = v[SIGNAL] if SIGNAL else None
        marker = (
            panels.outcome(v["ptc"], line if pd.notna(line) else None)
            if SIGNAL
            else panels.outcome(v["ptc"])
        )
        r = {
            "source": v["source"],
            "dose": v["level"],
            "panel": v["ptc"],
            "n": v["n"],
            "cell": SIGNAL or "",
            "signal": line,
            "plates": v[SIGNAL + "_plates"] if SIGNAL else None,
            "outcome": marker,
        }
        result[v["key"]][v["source"]].append(r)
    return result


def flags(bank, k, d):
    return [
        r
        for src in bank[k].values()
        for r in src
        if panels.ratio(d, r["dose"]) <= 2 and r["outcome"] == panels.WARNING
    ]


def compare(old, extra, bank, un):
    goals = []
    for r in old:
        if r["kind"] != "planned":
            continue
        item = {f: r[f] for f in ["name", "key", "high_uM", "low_uM"]}
        goals.append(
            dict(**item, prior="earlier", already_flagged=r["any_warning_nearby"])
        )
    for r in extra:
        item = {f: r[f] for f in ["name", "key", "high_uM", "low_uM"]}
        goals.append(dict(**item, prior="additional", already_flagged=""))
    if len(panels.unique(goals)) != len(goals):
        raise ValueError("Duplicate plans")
    output_rows = []
    measured = []
    for row in goals:
        key = row["key"]
        entry = dict(row)
        for prefix, t in [("solvent", bank), ("untreated", un)]:
            supported = set()
            warning = set()
            present = False
            for source, values in t[key].items():
                levels = []
                for side in ["high", "low"]:
                    dose = float(row[side + "_uM"])
                    links = [r for r in values if panels.ratio(r["dose"], dose) <= 2]
                    if not links:
                        continue
                    present = True
                    best = min(
                        links, key=lambda r: (panels.ratio(r["dose"], dose), r["dose"])
                    )
                    for r in links:
                        if r["outcome"] == panels.WARNING:
                            warning.add(source)
                        measured.append(
                            {
                                **row,
                                "control": prefix,
                                "side": side,
                                "nearest": int(r == best),
                                "fold": panels.ratio(r["dose"], dose),
                                **r,
                            }
                        )
                    if best["outcome"] == panels.KEPT:
                        levels.append(best["dose"])
                if len(set(levels)) == 2:
                    supported.add(source)
            entry[prefix] = (
                "warning"
                if warning
                else (
                    "both levels"
                    if supported
                    else ("partial" if present else "missing")
                )
            )
            entry[prefix + "_backing"] = "|".join(sorted(supported))
            entry[prefix + "_warnings"] = "|".join(sorted(warning))
        output_rows.append(entry)
    return pd.DataFrame(output_rows), pd.DataFrame(measured)


def opportunities(bank, un, planned):
    now, original = panels.load()
    reserved = set(planned.key)
    data = panels.resolve.profiles()
    other = defaultdict(list)
    for r in panels.read("media_limits/sources.csv"):
        other[r["key"]].append((float(r["free_min_uM"]), float(r["free_max_uM"])))
    entries = []
    for k, row in now.items():
        if (
            k in reserved
            or row["result"] != panels.MISSING
            or row["reference"] in ("none", "total upper bound")
        ):
            continue
        lo, hi = float(row["free_peak_min_uM"]), float(row["free_peak_max_uM"])
        if not 0 < lo <= hi:
            continue
        for source, values in bank[k].items():
            candidates = sorted(
                (
                    r["dose"]
                    for r in values
                    if r["dose"] <= min(10, lo) and r["outcome"] == panels.KEPT
                ),
                reverse=True,
            )
            for high, low in combinations(candidates, 2):
                if 2 * low > high:
                    continue
                reason = []
                if not panels.allowed((high, low), data[k], lo, hi):
                    reason.append("original selection")
                if any(
                    high > a or not panels.allowed((high, low), data[k], a, b)
                    for a, b in other[k]
                ):
                    reason.append("across estimates")
                if any(panels.conflicts(original[k], d) for d in [high, low]):
                    reason.append("earlier warning")
                if any(flags(bank, k, d) for d in [high, low]):
                    reason.append("solvent warning")
                if any(flags(un, k, d) for d in [high, low]):
                    reason.append("untreated warning")
                if k in panels.BLOCKED:
                    reason.append("identity")
                entries.append(
                    [
                        k,
                        row["name"],
                        source,
                        high,
                        low,
                        lo,
                        hi,
                        "|".join(reason),
                        int(not reason),
                    ]
                )
    return pd.DataFrame(
        entries,
        columns=[
            "key",
            "name",
            "source",
            "high_uM",
            "low_uM",
            "peak_low",
            "peak_high",
            "reasons",
            "eligible",
        ],
    )


def extras(obs):
    columns = [
        "endpoint",
        "readings",
        "below_80",
        "warning_only_here",
        "warning_only_panel",
    ]
    result = []
    for key, s in obs.groupby("test"):
        for label in ["net", "lung_ptc", "bone_ptc", "raw"]:
            m = s[s[label].notna()]
            if not len(m):
                continue
            x = m[label].lt(80)
            y = m.ptc.lt(80)
            result.append(
                [key + " " + label, len(m), x.sum(), (x & ~y).sum(), (~x & y).sum()]
            )
    return pd.DataFrame(result, columns=columns)


def examine(check):
    verify_freeze()
    raw = read(Path("sanger_results.csv.gz"))
    bank = samples(raw, "NC-1")
    un = samples(raw, "NC-0")
    prior, measured = compare(
        panels.read("pairs.csv"), panels.read("proposed.csv"), bank, un
    )
    menu = opportunities(bank, un, prior)
    output("followups.csv", prior, check)
    output("linked_levels.csv", measured, check)
    output("additional_checks.csv", menu, check)
    output("alternative_signals.csv", extras(read(Path("observations.csv"))), check)
    print(SITE, prior.solvent.value_counts().to_dict())
    print("Full pairs", list(prior[prior.solvent.eq("both levels")].name))
    print("Untreated warnings", list(prior[prior.untreated.eq("warning")].name))
    print(
        "Further",
        list(menu[menu.eligible.eq(1)].name.unique()),
        "out of",
        list(menu.name.unique()),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    examine(cli.parse_args().check)

"""Audit exact profile pairs and count distinct plate-level observations."""

import argparse
from collections import Counter, defaultdict

from compare import REFERENCE, compare, group, observations
from routes import STUDY, possible, prior, save


def selected(windows, visits):
    chosen = defaultdict(set)
    for r in windows:
        if r["scenario"] == REFERENCE and r["view"] == "wells" and r["low"] is not None:
            for dose in [r["low"], r["high"]]:
                chosen[r["key"], dose].add((r["group"], r["kind"]))
    if STUDY == "alz":
        for r in visits:
            if r["view"] == "wells":
                chosen[r["key"], r["level"]].add(("NEAT", "Visit context only"))
    return chosen


def individual(windows, visits, data):
    selected_levels = selected(windows, visits)
    cuts = prior.lab.cutoffs()
    out = []
    seen = set()
    names = {r["key"]: r["name"] for r in windows + visits}
    for r in prior.read("equal_repeats/plates.csv.gz"):
        k = r["key"]
        key = k, float(r["pert_dose"])
        if key not in selected_levels:
            continue
        unit = (key, r["rna_plate"])
        if unit in seen:
            raise ValueError("Duplicate unit")
        seen.add(unit)
        labels = selected_levels[key]
        d = data["wells", k][key[1]]
        a, b = cuts["direct"], cuts["separate"]

        def hit(col, threshold, r=r):
            return int(float(r[col]) > threshold) if r[col] else None

        out.append(
            {
                "key": k,
                "name": names[k],
                "kind": "|".join(sorted({c for _, c in labels})),
                "groups": "|".join(sorted({g for g, _ in labels})),
                "level": key[1],
                "plate": r["rna_plate"],
                "wells": r["wells"],
                "growth": d.growth,
                "direct": r["direct"],
                "particle": r["separate"],
                "cutoff": a,
                "particle_cutoff": b,
                "hit": hit("direct", a),
                "particle_hit": hit("separate", b),
                "adjusted_direct": r["adjusted_direct"],
                "adjusted_particle": r["adjusted_separate"],
                "adjusted_hit": hit("adjusted_direct", a),
                "adjusted_particle_hit": hit("adjusted_separate", b),
            }
        )
    counts = Counter((r["key"], r["level"]) for r in out)
    if counts != {key: data["wells", key[0]][key[1]].plates for key in selected_levels}:
        raise ValueError("Different plate count")
    return out


def exact(windows, data):
    # Mandate the profile's chosen levels without substitution, even if another well level is closer.
    out = []
    for r in windows:
        if r["view"] != "profile" or r["scenario"] != REFERENCE or r["low"] is None:
            continue
        levels = data["wells", r["key"]]
        h, l = levels.get(r["high"]), levels.get(r["low"])
        known = h is not None and l is not None
        out.append(
            {
                "key": r["key"],
                "name": r["name"],
                "group": r["group"],
                "high": r["high"],
                "low": r["low"],
                "same_choice": r["same_pair"],
                "both_available": int(known),
                "high_plates": h.plates if h else None,
                "low_plates": l.plates if l else None,
                "profile": r["direct"],
                "profile_particle": r["particle"],
                "wells": prior.verdict(h, l, "direct") if known else None,
                "wells_particle": prior.verdict(h, l, "particle") if known else None,
                "all_repeat": int(h.repeated and l.repeated) if known else None,
            }
        )
    return out


def sensitivity(sources, data):
    # Any twofold pair selected by the original rule, over all ceilings through the largest catalogue total.
    out = []
    for k, rows in sources.items():
        valid = [float(t["total_uM"]) for t in rows if t["status"] == "Screened"]
        if not valid:
            continue
        cap = max(valid)
        for v in prior.VIEWS:
            for h, l in possible(data[v, k], cap):
                out.append(
                    {
                        "key": k,
                        "name": rows[0]["name"],
                        "view": v,
                        "total_lead_uM": cap,
                        "high": h.dose,
                        "low": l.dose,
                        "high_growth": h.growth,
                        "low_growth": l.growth,
                        "direct": prior.verdict(h, l, "direct"),
                        "particle": prior.verdict(h, l, "particle"),
                        "both_signals": int(h.direct and l.direct),
                        "both_particle": int(h.particle and l.particle),
                    }
                )
    return out


def run(check):
    data = prior.inputs()[1]
    sources = group(prior.read("other_routes/screen.csv"))
    windows = compare(sources, prior.read("other_routes/groups.csv"), data)
    visits = observations(data, sources)
    plates = individual(windows, visits, data)
    save("plates.csv", plates, check)
    out = exact(windows, data)
    if out:
        save("exact.csv", out, check)
    options = sensitivity(sources, data)
    if options:
        save("options.csv", options, check)
    print(
        STUDY,
        len(plates),
        "readings",
        len(out),
        "same levels",
        len(options),
        "sensitivity pairs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

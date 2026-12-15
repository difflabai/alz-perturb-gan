"""Replay every measured concentration pair compatible with each human reference."""

import argparse
from collections import defaultdict

from audit import GAP, HERE, OLD, PASS, dump, lookup, read, windows


def evaluate(steps, source):
    units = source["peak_units"]
    mw = float(source["parent_MW"])
    raw_low, raw_high, ppb_min, ppb_max = (
        float(source[k])
        for k in ["peak_low", "peak_high", "ppb_lower_pct", "ppb_upper_pct"]
    )
    if not (0 < raw_low <= raw_high and 0 <= ppb_min <= ppb_max <= 100 and mw > 0):
        raise ValueError("Invalid human record")
    scale = {"uM": 1.0, "ng/mL": 1 / mw}[units]
    floor = raw_low * scale * (100 - ppb_max) / 100
    limit = raw_high * scale * (100 - ppb_min) / 100
    # An upper bound can exclude every qualifying pair. It cannot impute a peak.
    in_range = [lookup(steps, floor)] + [s for s in steps if floor < s[0] <= limit]
    calls = {s[-1] for s in in_range}
    required = min((s[0] for s in steps if s[-1] in {PASS, GAP}), default=None)
    if required is None:
        raise ValueError("No target interval for this drug")
    max_hours = None
    if source["auc_ng_h_per_ml"]:
        # Nonnegative concentrations: time above c times c cannot exceed the area.
        # Use TOTAL parent area for a conservative bound even with unknown binding.
        max_hours = float(source["auc_ng_h_per_ml"]) / mw / required
        if max_hours <= 0:
            raise ValueError("Invalid exposure area")
    return {
        "free_lower_uM": format(floor, ".8g"),
        "free_upper_uM": format(limit, ".8g"),
        "required_at_least_uM": format(required, ".8g"),
        "possible_at_reference": " | ".join(sorted(calls)),
        "consistent_at_peak": int(calls == {PASS}),
        "max_mean_hours_at_required_level": format(max_hours, ".8g")
        if max_hours
        else "",
    }


def build():
    levels = defaultdict(list)
    for r in read(OLD / "concentrations.csv"):
        levels[r["key"]].append(dict(r, dose=float(r["pert_dose"])))
    target = {
        r["name"]: r["key"]
        for r in read(HERE / "intervals.csv")
        if r["result"] in {PASS, GAP}
    }
    inputs = read(HERE / "human.csv")
    if {s["name"] for s in inputs} != set(target):
        raise ValueError("Every possible lead needs an exposure review")
    rows = []
    for record in inputs:
        key = target[record["name"]]
        scores = evaluate(windows(levels[key]), record)
        rows.append(
            {
                "key": key,
                **{k: record[k] for k in ["name", "context", "route"]},
                **scores,
            }
        )
    return dump(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    path = HERE / "studies.csv"
    data = build()
    if check:
        if path.read_text() != data:
            raise ValueError("Stale human exposure results")
    else:
        path.write_text(data)

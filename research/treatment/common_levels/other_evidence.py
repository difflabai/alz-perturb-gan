"""What changes with other time points or if some drug binds in the dish?"""

import argparse
from collections import defaultdict

from compare_levels import (
    HERE,
    HIGHEST,
    LOWEST,
    OPEN,
    STUDY,
    audit,
    points,
    read_inputs,
    resolve,
    write,
)


def other_times(rows):
    grouped = defaultdict(list)
    for r in audit.read(HERE / "times.csv"):
        k = r["key"]
        if r["name"] != rows[k]["name"]:
            raise ValueError("Timing identity")
        grouped[k, float(r["pert_time"])].append(float(r["pert_dose"]))
    for (k, h), values in sorted(grouped.items()):
        obs = rows[k]
        peak = obs[LOWEST]
        high = max((d for d in values if peak and d <= float(peak)), default=0)
        low = max((d for d in values if 2 * d <= high), default=0)
        yield {
            "key": k,
            "name": obs["name"],
            "status": obs["result"],
            "hours": h,
            "ceiling": peak,
            "profiles": len(values),
            "highest": high or "",
            "partner": low or "",
        }


def extra(rows, data, roster):
    for source in audit.read(HERE / "media.csv"):
        k = source["key"]
        obs = rows[k]
        if source["name"] != obs["name"] or source["inchikey"] != roster[k]["inchikey"]:
            raise ValueError("Medium identity")
        available = float(source["available"])
        if not available > 0:
            raise ValueError("Invalid free fraction")
        lo, hi = obs[LOWEST], obs[HIGHEST]
        entry = {
            "source_row": source["source_row"],
            "key": k,
            "name": obs["name"],
            "result": obs["result"],
            "available": available,
            "nominal_low": float(lo) / available if lo else "",
            "nominal_high": float(hi) / available if hi else "",
        }
        for method in ("outcome", "pg"):
            steps = points(data[k], method)
            intervals = (
                resolve.span(steps, float(lo) / available, float(hi) / available)
                if lo
                else []
            )
            entry[method] = " | ".join(sorted({step[-1] for step in intervals}))
            if method == "outcome":
                entry["comparable"] = (
                    int(all(b is not None for _, _, b, _ in intervals)) if lo else ""
                )
                entry["any_level"] = (
                    int(all(a is not None for _, a, _, _ in intervals)) if lo else ""
                )
        yield entry


def run(check):
    rows, data, roster = read_inputs()
    times = list(other_times(rows))
    medium = list(extra(rows, data, roster))
    write("other_times.csv", times, check)
    write("other_media.csv", medium, check)
    for group, x in [("times", times), ("external media", medium)]:
        known = [r for r in x if r.get("status", r.get("result")) == OPEN]
        print(
            STUDY,
            group,
            "medicines",
            len({r["key"] for r in x}),
            "open",
            len({r["key"] for r in known}),
            "pairs",
            sorted(
                {r["name"] for r in known if r.get("partner") or r.get("comparable")}
            ),
            "gene matches",
            sorted(
                {
                    r["name"]
                    for r in x
                    if set(r.get("outcome", "").split(" | "))
                    & {audit.PASS, audit.WARN, audit.GAP}
                }
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

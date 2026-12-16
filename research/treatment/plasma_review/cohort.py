"""Identity, input and concentration checks shared across the three reports."""

import hashlib
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "missing_levels"))
import measurements as lab
import windows

sys.path.insert(0, str(ROOT / "exposure_gaps"))
import cost
import exposure
import menu

__all__ = [
    "ROOT",
    "close",
    "cost",
    "enrolled",
    "exposure",
    "fold",
    "lab",
    "menu",
    "nominal",
    "read",
    "save",
    "scope",
    "selected",
    "span",
    "states",
    "tag",
    "verify",
    "windows",
]


def read(name):
    return lab.read(HERE / name)


def save(name, rows, check, fields=None):
    lab.emit(str(HERE / name), rows, check, fields)


def verify():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, file = line.split()
        if hashlib.sha256((HERE / file).read_bytes()).hexdigest() != digest:
            raise ValueError("Input changed " + file)


def enrolled():
    return lab.index(
        r
        for r in lab.read("extended/enrolled.csv")
        if r["group"] in {"original", "added"}
    )


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-15, rel_tol=1e-10)


def fold(a, b):
    a, b = map(lab.positive, (a, b))
    return max(a, b) / min(a, b)


def selected(r, enroll):
    if r["gap"] == "material":
        return False
    return (
        not r["free_peak_min_uM"]
        or lab.numeric(r["free_peak_min_uM"]) == 0
        or (
            enroll["total_1"]
            and enroll["total_2"]
            and fold(enroll["total_1"], enroll["total_2"]) >= 20
        )
        or r["name"] == "amiloride"
    )


def scope(cohort, scope_rows):
    en = enrolled()
    if en.keys() != cohort.keys():
        raise ValueError("Eligibility changed")
    limits = lab.index(lab.read("media_limits/limits.csv"))
    targets = lab.index(scope_rows)
    if len(targets) != 108 or sum(int(d["priority"]) for d in scope_rows) != 48:
        raise ValueError("Cross-project scope")
    active = {k for k, r in cohort.items() if selected(r, en[k])}
    if active != {
        k for k, s in targets.items() if lab.STUDY in s["studies"].split("|")
    }:
        raise ValueError("Scope changed")
    for k in active:
        if (
            any(en[k][f] != targets[k][f] for f in ("name", "inchikey"))
            or en[k]["name"] != cohort[k]["name"]
        ):
            raise ValueError("Mismatched structure")
        if (limits[k]["question"] == "need a blood study") != (
            lab.STUDY in targets[k]["pair_missing_peak"].split("|")
        ):
            raise ValueError("Priority changed")
    return active


def states(levels, start, stop):
    """The rule is constant between consecutive observed concentrations."""
    if not 0 <= start <= stop < math.inf:
        raise ValueError("Bounds")
    steps = sorted({start} | {v for v in levels if start < v <= stop})
    for idx, boundary in enumerate(steps):
        high, low = windows.select(levels, boundary)
        h, l = levels.get(high), levels.get(low)
        item = {
            "from_uM": boundary,
            "until_uM": steps[idx + 1] if idx + 1 < len(steps) else stop,
            "include_right": int(idx == len(steps) - 1),
            "count": sum(x <= boundary for x in levels),
            "high_uM": high or "",
            "low_uM": low or "",
        }
        for view in windows.VIEWS:
            item[view] = (
                windows.verdict(h, l, view) if l else ("one level" if h else "no level")
            )
        for label, x in (("high", h), ("low", l)):
            for field in (
                "score",
                "pg_score",
                "direct",
                "particle",
                "growth",
                "plates",
                "repeated",
                "repeated_pg",
            ):
                value = getattr(x, field, None)
                item[label + "_" + field] = (
                    ""
                    if value is None
                    else int(value)
                    if isinstance(value, bool)
                    else value
                )
        yield item


def span(values, field):
    return " | ".join(sorted({v[field] for v in values}))


def nominal(levels, limit):
    return next(states(levels, limit, limit))


def tag(item):
    return "pair" if item["low_uM"] else "no pair"

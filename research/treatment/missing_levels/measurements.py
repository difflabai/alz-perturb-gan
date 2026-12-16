"""Read the two measured views in their original units, keeping paired IDs exact."""

import csv
import gzip
import io
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "available_peaks"))
from roster import ROOT, STUDY, grouped, index, positive, read


def emit(file, records, check, fields=None):
    path = HERE / file
    stream = io.StringIO()
    out = csv.DictWriter(
        stream, fieldnames=fields or list(records[0]), lineterminator="\n"
    )
    out.writeheader()
    out.writerows(records)
    raw = stream.getvalue().encode("utf-8")
    if check:
        blob = path.read_bytes()
        if path.suffix == ".gz":
            blob = gzip.decompress(blob)
        if raw != blob:
            raise ValueError("Changed output " + file)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def local(file):
    return read("missing_levels/" + file)


def numeric(x):
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("Missing observation")
    return v


def optional(x):
    return numeric(x) if x != "" else None


@dataclass(frozen=True)
class Level:
    dose: float
    direct: bool
    particle: bool
    growth: str
    anchor: float | None
    plates: int
    repeated: bool | None
    repeated_pg: bool | None
    adjusted: bool | None
    adjusted_pg: bool | None
    adjusted_repeat: bool | None
    corroborated: bool | None
    score: float
    pg_score: float

    @property
    def agree(self):
        return self.direct and self.particle

    def __post_init__(self):
        positive(self.dose)
        if (
            self.dose > 10
            or self.plates < 0
            or self.growth not in {"clear", "unknown", "warning"}
        ):
            raise ValueError(self)
        if self.growth != "unknown" and not self.anchor:
            raise ValueError("Missing growth concentration")
        if self.repeated and (not self.direct or self.plates < 2):
            raise ValueError("Repeat logic")
        if self.repeated_pg and (not self.particle or self.plates < 2):
            raise ValueError("PG repeat logic")


def unit(r, col="pert_dose"):
    return r["key"], positive(r[col])


def byunit(rows, field="pert_dose"):
    out = {}
    for row in rows:
        point = unit(row, field)
        if point in out:
            raise ValueError("Duplicate dose " + str(point))
        out[point] = row
    return out


def extra(r):
    if STUDY == "copd":
        return numeric(r["median"]) > 0.05 and int(r["positive"]) >= 5
    if STUDY == "osteo":
        return numeric(r["external"]) > 0.05
    return None


def study():
    cohort = index(read("available_peaks/current.csv"))
    before = index(read("exposure_gaps/current.csv"))
    summary = index(read("available_peaks/adjustments.csv"))
    refs = grouped([r for r in read("media_limits/sources.csv") if r["active"] == "1"])
    for k, r in cohort.items():
        if r["result"] != summary[k]["current"] or r["name"] != before[k]["name"]:
            raise ValueError("Different list")
        if not summary[k]["review"] and r != before[k]:
            raise ValueError("Earlier decision changed")
        if bool(r["free_peak_max_uM"]) != bool(refs[k]):
            raise ValueError("Missing limit " + k)
        if refs[k]:
            ranges = [
                (numeric(x["free_min_uM"]), numeric(x["free_max_uM"])) for x in refs[k]
            ]
            if any(a < 0 or a > b for a, b in ranges):
                raise ValueError("Bad interval")
            if (min(p[0] for p in ranges), max(p[1] for p in ranges)) != (
                numeric(r["free_peak_min_uM"]),
                numeric(r["free_peak_max_uM"]),
            ):
                raise ValueError("Recheck active boundaries " + k)
    if (
        cohort.keys() != summary.keys()
        or cohort.keys() != before.keys()
        or refs.keys() - cohort.keys()
    ):
        raise ValueError("Cohort mismatch")
    return cohort, summary, refs


def cutoffs():
    c = {r["view"]: positive(r["cutoff"]) for r in read("individual_wells/cutoffs.csv")}
    if (
        c["score"]
        != json.loads((ROOT / "extended/summary.json").read_text())["threshold"]
    ):
        raise ValueError("Profile threshold changed")
    return c


def published(cohort):
    c = cutoffs()["score"]
    plates = byunit(read("quality/levels.csv"), "level_uM")
    source = byunit(
        [r for r in read("extended/concentrations.csv.gz") if r["key"] in cohort]
    )
    counterpart = byunit(
        [r for r in read("extended/signals.csv.gz") if r["key"] in cohort]
    )
    if not (source.keys() == counterpart.keys() == plates.keys()):
        raise ValueError("Mismatched levels")
    for (k, d), row in sorted(source.items()):
        axes = counterpart[k, d]
        direct = numeric(row["score"])
        pg = numeric(axes["separate"])
        if direct != numeric(axes["direct"]) or (direct > c) != (
            row["outcome"] == "pass"
        ):
            raise ValueError("Mismatch " + str((k, d)))
        yield (
            k,
            Level(
                d,
                direct > c,
                pg > c,
                row["growth"],
                optional(row["anchor"]),
                int(plates[k, d]["passing_plates"]),
                None,
                None,
                None,
                None,
                None,
                extra(axes),
                direct,
                pg,
            ),
        )


def held_wells():
    bad = {
        (r["key"], r["pert_id"])
        for r in read("available_peaks/material.csv")
        if r["decision"] not in {"consistent", "supported by earlier structure"}
    }
    return {
        unit(r)
        for r in read("individual_wells/well_scores.csv.gz")
        if r["qc_pass"] == "1"
        and r["role"] == "listed"
        and (r["key"], r["pert_id"]) in bad
    }


def individual(cohort):
    cuts = cutoffs()
    a, b = cuts["direct"], cuts["separate"]
    rows = byunit(
        [x for x in read("individual_wells/levels.csv.gz") if x["role"] == "listed"]
    )
    plates = defaultdict(dict)
    for r in read("individual_wells/plates.csv.gz"):
        if r["key"] not in cohort:
            continue
        pt = unit(r)
        name = r["rna_plate"]
        if not name or name in plates[pt]:
            raise ValueError("Repeated plate")
        plates[pt][name] = r
    if set(rows) != set(plates):
        raise ValueError("Missing plate")
    ext = (
        None if STUDY == "alz" else byunit(read("individual_wells/other_views.csv.gz"))
    )
    if ext is not None and ext.keys() != rows.keys():
        raise ValueError("Missing alternate direction")
    for (k, d), r in sorted(rows.items()):
        current = list(plates[k, d].values())
        n = len(current)
        x = numeric(r["direct"])
        y = numeric(r["separate"])
        lo = min(numeric(p["direct"]) for p in current)
        pg_lo = min(numeric(p["separate"]) for p in current)
        if (
            n != int(r["plates"])
            or lo != numeric(r["lowest"])
            or pg_lo != numeric(r["pg_lowest"])
        ):
            raise ValueError("Plate summary " + k)
        secondary = extra(ext[k, d]) if ext else None
        if ext and str(secondary) != ext[k, d]["consistent"]:
            raise ValueError("Different secondary result")
        adj = [optional(r["adjusted_direct"]), optional(r["adjusted_separate"])]
        if (adj[0] is None) != (adj[1] is None):
            raise ValueError("Missing adjusted view")
        valid = all(int(p["controls"]) >= 4 for p in current)
        if valid != (adj[0] is not None):
            raise ValueError("Wrong number of controls")
        ad, ap = (adj[0] > a, adj[1] > b) if valid else (None, None)
        repeated_adj = (
            n >= 2
            and ad
            and ap
            and all(
                numeric(p["adjusted_direct"]) > a
                and numeric(p["adjusted_separate"]) > b
                for p in current
            )
            if valid
            else None
        )
        yield (
            k,
            Level(
                d,
                x > a,
                y > b,
                r["growth"],
                optional(r["anchor"]),
                n,
                n >= 2 and min(x, lo) > a,
                n >= 2 and min(y, pg_lo) > b,
                ad,
                ap,
                repeated_adj,
                secondary,
                x,
                y,
            ),
        )


def load():
    cohort, _summary, refs = study()
    held = held_wells()
    data = defaultdict(dict)
    for assay, records in [
        ("profile", published(cohort)),
        ("wells", individual(cohort)),
    ]:
        seen = set()
        for k, x in records:
            seen.add(k)
            if cohort[k]["gap"] == "material" or (
                assay == "wells" and (k, x.dose) in held
            ):
                continue
            data[assay, k][x.dose] = x
        if seen != cohort.keys():
            raise ValueError("Missing drugs " + assay)
    for k, r in cohort.items():
        if r["gap"] == "material":
            continue
        if any(not data[s, k] for s in ["profile", "wells"]):
            raise ValueError("No usable data " + k)
        if r["free_peak_min_uM"] and r["levels_in_range"] != "":
            limit = float(r["free_peak_min_uM"])
            count = sum(d <= limit for d in data["profile", k])
            if count != int(r["levels_in_range"] or 0):
                raise ValueError(
                    ("Range", r["name"], count, r["levels_in_range"], limit)
                )
    return cohort, refs, data


if __name__ == "__main__":
    panel, refs, data = load()
    print(
        {
            s: sum(len(d) for (source, k), d in data.items() if source == s)
            for s in ["profile", "wells"]
        }
    )

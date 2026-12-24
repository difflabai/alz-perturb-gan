"""Put absolute risks, exclusion sensitivity and recurrent events in separate files."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import counts
from extract import tsv
from registry import HERE, check, read_csv, save_csv

FOUR = ("treated", "n_treated", "control", "n_control")


def arms(row):
    return tuple(int(row[k]) for k in FOUR)


def index(rows):
    out = {(r["comparison"], r["endpoint"]): r for r in rows}
    check(len(rows) == len(out), "Duplicate measure")
    return out


def paper_link(row, refs, labels):
    k = row["study"]
    loc = row["locator"]
    if loc == "corrected":
        return "https://jamanetwork.com/journals/jama/fullarticle/186060"
    if loc == "label":
        return labels["alendronate" if k == "fit" else "zoledronate"]
    if loc.startswith("T"):
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{refs[k]['pmc']}/#{loc}"
    if loc in ("article", "journal"):
        return "https://doi.org/" + refs[k]["doi"]
    check(loc in ("abstract", "abstract_and_label"), "Missing source")
    return "https://pubmed.ncbi.nlm.nih.gov/" + refs[k]["pmid"] + "/"


def extra_counts(refs, labels):
    sources = {k["study"]: k["area"] for k in tsv("sources.tsv")}
    rows = []
    for item in tsv("supplement.tsv"):
        k = item["study"]
        rows.append(
            {
                "area": sources[k],
                **item,
                **counts.risk(*arms(item)),
                "source": paper_link(item, refs, labels),
                "second_source": labels["alendronate"]
                if item["locator"] == "abstract_and_label"
                else "",
            }
        )
    check(
        len({(r["study"], r["endpoint"]) for r in rows}) == len(rows),
        "Repeated comparison",
    )
    return rows


def rates(refs):
    for row in tsv("rates.tsv"):
        x, y, ratio, low, high = [
            float(row[k])
            for k in ("treated_rate", "control_rate", "rate_ratio", "lower", "upper")
        ]
        check(
            all(math.isfinite(v) for v in [x, y, ratio, low, high])
            and min(x, y) >= 0
            and 0 < low <= ratio <= high,
            "Invalid rates or interval",
        )
        yield {
            **row,
            "difference_per_person_year": x - y,
            "source": "https://doi.org/" + refs[row["study"]]["doi"],
        }


def missing(records, extra):
    """Only analyze exclusions that can be counted. Never impute deaths as successes."""
    supp = {(r["study"], r["endpoint"]): r for r in extra}
    stops = [arms(r) for r in extra if r["study"] == "gal_stop"]
    x, n, y, m = arms(records["gal_stop", "nonadherent"])
    check(
        sum(c[0] for c in stops) == x
        and sum(c[2] for c in stops) == y
        and all((c[1], c[3]) == (n, m) for c in stops),
        "Reasons do not partition nonadherence",
    )
    lost, _, lost_c, _ = arms(supp["gal_stop", "no_assessment"])
    for trial, endpoint, observed in [
        ("gal_stop", "known_nonadherent", (x - lost, n - lost, y - lost_c, m - lost_c)),
        ("sprint", "dementia", arms(records["sprint", "dementia"])),
        ("team_e", "dependent", arms(records["team_e", "dependent"])),
        ("macro", "any_flare", arms(supp["macro", "any_flare"])),
        ("quit", "quit52", arms(records["quit", "quit52"])),
        ("freedom", "spine", arms(records["freedom", "spine"])),
    ]:
        _, a, _, b = arms(records[trial, "incomplete"])
        low, high = counts.bounds(*observed, a, b)
        data = counts.risk(*observed)
        check(low <= data["difference_pp"] <= high, "Bounds")
        yield {
            "comparison": trial,
            "endpoint": endpoint,
            **data,
            "started": a,
            "started_control": b,
            "exclusion_min_pp": low,
            "exclusion_max_pp": high,
        }


def report_checks(records):
    """Diagnostic only. Never patch a registry value with a limit midpoint."""
    for k in ["boreas", "notus"]:
        r = records[k, "flare"]
        x, y, diff, lo, hi = map(
            float,
            [
                r[s]
                for s in (
                    "treated",
                    "control",
                    "reported_value",
                    "control_lo",
                    "control_hi",
                )
            ],
        )
        yield {
            "comparison": k,
            "treated": x,
            "control": y,
            "difference": x - y,
            "registry_contrast": diff,
            "residual": x - y - diff,
            "implied_control": x - diff,
            "control_lower": lo,
            "control_upper": hi,
            "log_interval_midpoint": math.sqrt(lo * hi),
        }


def run(folder):
    records = index(read_csv(folder / "records.csv"))
    refs = {r["study"]: r for r in read_csv(folder / "papers.csv")}
    labels = {r["id"]: r["link"] for r in read_csv(folder / "labels.csv")}
    extra = extra_counts(refs, labels)
    save_csv(folder / "supplement.csv", extra)
    save_csv(folder / "rates.csv", list(rates(refs)))
    save_csv(folder / "missing.csv", list(missing(records, extra)))
    save_csv(folder / "dupilumab.csv", list(report_checks(records)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=HERE / "tables")
    run(p.parse_args().tables)

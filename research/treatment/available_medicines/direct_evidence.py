"""Sensitivity checks on direct comparisons. G is galantamine and D is donepezil."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from math import isclose, sqrt
from pathlib import Path

import adverse
import appraise
import counts
import extract
import market
from direct_sources import FOLDER
from registry import HERE, check, read_csv, save_csv

T95 = 2.10092204024096  # conservative lower bound of 18 degrees of freedom in Welch intervals
T18 = 2.878440472713585  # 99.5th percentile, checked with scipy.stats.t
USAGE = {"donepezil": 1, "galantamine": 2, "galantamine_er": 1, "galantamine_24": 1}
PARENT = HERE / "tables"


def pair(r):
    return tuple(float(r[k]) for k in ("g", "g_spread", "d", "d_spread"))


def interval(value, se):
    return {
        "estimate": value,
        "se": se,
        "low": value - counts.Z * se,
        "high": value + counts.Z * se,
    }


def index():
    src = extract.tsv(FOLDER / "function.tsv")
    rows = {(r["trial"], r["measure"], r["visit"]): r for r in src}
    check(len(src) == len(rows) == 18, "Function rows")
    return rows


def visit_contrasts(data):
    for (trial, measure, visit), r in data.items():
        if visit == "entry":
            continue
        if r["type"] == "figure_change":
            check(not r["g_spread"] and not r["d_spread"], "Check figure uncertainty")
            g, d = float(r["g"]), float(r["d"])
        else:
            g, u, d, v = pair(r)
            check(min(u, v) > 0, "Expected positive dispersion")
        sign = int(r["direction"]) if r["direction"] else None
        check(
            r["type"]
            in (
                "change_sd",
                "change_se",
                "level_sd",
                "figure_change",
                "ambiguous",
                "descriptive",
            ),
            "Invalid measure",
        )
        baseline = data.get((trial, measure, "entry"))
        simple = g - d
        change = simple
        if baseline is not None:
            pre, _, other, _ = pair(baseline)
            change -= pre - other
        scaled = (
            100 * sign * change / float(r["scale_max"])
            if sign and r["scale_max"]
            else ""
        )
        if r["type"] == "change_se":
            check(
                baseline is None and not r["n_g"] and not r["n_d"],
                "SEs do not require another division",
            )
            ci = interval(sign * change, sqrt(u * u + v * v))
            contrast = "change"
        elif r["type"] in ("change_sd", "level_sd"):
            # For separate level means, the interval is only for the endpoint.
            check((r["type"] == "level_sd") == bool(baseline), "Baseline row missing")
            ci = interval(
                sign * simple, sqrt(u * u / int(r["n_g"]) + v * v / int(r["n_d"]))
            )
            contrast = "end" if baseline else "change"
        else:
            check(
                (r["type"] == "ambiguous") == (sign is None), "Verify score direction"
            )
            ci = {k: "" for k in ("estimate", "se", "low", "high")}
            contrast = "unknown"
        yield dict(
            trial=trial,
            measure=measure,
            visit=visit,
            raw_change_g_minus_d=change,
            oriented_change=change * sign if sign else "",
            change_per_100=scaled,
            interval_for=contrast,
            **ci,
        )


def conditional(mean_g, se_g, mean_d, se_d, rho):
    check(-1 <= rho <= 1 and min(se_g, se_d) > 0, "Invalid uncertainty")
    return interval(
        mean_g - mean_d, sqrt(max(0, se_g**2 + se_d**2 - 2 * rho * se_g * se_d))
    )


def bristol(data):
    # Greater loss is worse. Reverse the means, not the SEs.
    g, u, d, v = pair(data["uk", "Bristol", "52 weeks"])
    for rho in (-1, -0.5, 0, 0.5, 1):
        ci = conditional(-g, u, -d, v, rho)
        yield {
            "correlation": rho,
            **ci,
            **{k + "_per100": 100 * x / 60 for k, x in ci.items()},
        }


def uk_counts(events):
    """Match a sponsor's patient flow to two published safety denominators."""
    flow = extract.tsv(FOLDER / "uk_flow.tsv")
    entries = {r["outcome"]: (int(r["g"]), int(r["d"])) for r in flow}
    check(
        len(flow) == len(entries) == 6
        and all(n >= 0 for arm in entries.values() for n in arm),
        "Incomplete sponsor tally",
    )
    full = tuple(sum(z) for z in zip(*entries.values(), strict=True))
    ga, ng, da, nd = appraise.arms(events["uk", "deaths"])
    check(
        (ng, nd) == full and (ga, da) == entries["deaths"],
        "Cannot reconcile total or deaths",
    )
    entries["incomplete"] = tuple(
        n - c for n, c in zip(full, entries["completed"], strict=True)
    )
    entries["nonfatal_exit"] = tuple(
        n - c for n, c in zip(entries["incomplete"], entries["deaths"], strict=True)
    )
    entries["ae_or_death"] = tuple(
        n + c for n, c in zip(entries["stopped_ae"], entries["deaths"], strict=True)
    )
    for label, (g, d) in entries.items():
        yield {"outcome": label, **counts.risk(g, ng, d, nd)}


def uk_tipping(data, flow):
    """One-arm departures from carried-forward values for surviving discontinuers."""
    a, _, b, _ = pair(data["uk", "Bristol", "52 weeks"])
    delta = b - a
    (exited,) = [r for r in flow if r["outcome"] == "nonfatal_exit"]
    x, n, y, m = appraise.arms(exited)
    check(x == y == 17 and (n, m) == (97, 91), "Check surviving exits")
    # Illustration on the full sponsor denominator. The actual LOCF subset is unknown.
    for arm, affected, total, direction, target in [
        ("g", x, n, -1, 0),
        ("g", x, n, -1, -1.8),
        ("d", y, m, 1, 1.8),
        ("d", y, m, 1, 6),
    ]:
        lost = (target - delta) * total / affected / direction
        check(
            lost >= 0
            and isclose(
                delta + direction * affected * lost / total, target, abs_tol=1e-10
            ),
            "Departure direction",
        )
        yield {
            "arm_losing_more": arm,
            "nonfatal_exits": affected,
            "arm_n": total,
            "starting_contrast": delta,
            "target_contrast": target,
            "required_extra_loss_per_exit": lost,
        }


def critical(start, end, n, crit):
    check(n >= 2 and crit > 0, "Inputs")
    diff = end[0] - start[0]
    check(start[1] > 0 and end[1] > 0 and diff != 0, "Positive SDs and nonzero change")
    return (start[1] ** 2 + end[1] ** 2 - n * (diff / crit) ** 2) / (
        2 * start[1] * end[1]
    )


def paired(data):
    start = data["japan", "FAQ", "entry"]
    end = data["japan", "FAQ", "12 months"]
    ng, nd = [int(end["n_" + k]) for k in ("g", "d")]
    check(
        ng == nd == 19 and start["n_g"] == end["n_g"] and start["n_d"] == end["n_d"],
        "Scenario requires 19 per arm",
    )
    a, u, b, v = pair(start)
    c, w, d, x = pair(end)
    threshold = critical((a, u), (c, w), ng, T18)
    g = c - a
    other = d - b
    for r1 in (0, 0.5, 0.75, 0.9):
        for r2 in (0, 0.5, 0.75, 0.9):
            sig_g = conditional(c, w, a, u, r1)["se"] / sqrt(ng)
            sig_d = conditional(d, x, b, v, r2)["se"] / sqrt(nd)
            normal = conditional(-g, sig_g, -other, sig_d, 0)
            yield dict(
                rho_g=r1,
                rho_d=r2,
                minimum_rho_g_for_reported_p=threshold,
                consistent_with_g_p=int(abs(g / sig_g) > T18),
                **normal,
                low_df18=normal["estimate"] - T95 * normal["se"],
                high_df18=normal["estimate"] + T95 * normal["se"],
            )


def unobserved(data, events):
    (point,) = [
        r
        for r in visit_contrasts(data)
        if (r["trial"], r["measure"], r["visit"]) == ("japan", "FAQ", "12 months")
    ]
    k, n, l, m = appraise.arms(events["japan", "incomplete"])
    check(k == l == 6 and n == m == 25, "Missing group sizes")
    gap = point["oriented_change"]
    for name, target in [
        ("donepezil_margin", -0.9),
        ("equal", 0),
        ("galantamine_margin", 0.9),
    ]:
        # Each missing group contributes six of 25 changes. A positive shift favors G.
        need = (target * n - gap * (n - k)) / k
        check(
            isclose(((n - k) * gap + k * need) / n, target, abs_tol=1e-10),
            "Restoring target",
        )
        yield {
            "boundary": name,
            "threshold": target,
            "required_gap_among_missing": need,
            "if_no_difference_among_missing": gap * (n - k) / n,
        }


def rounding(n, s):
    """Integer possibilities under ordinary decimal rounding. Never impute these as observations."""
    reported = Decimal(s)
    check(n > 0 and 0 <= reported <= 100, "Check published percentage")
    return [
        j
        for j in range(n + 1)
        if (Decimal(100 * j) / n).quantize(reported, rounding=ROUND_HALF_UP) == reported
    ]


def proportions(events):
    for r in extract.tsv(FOLDER / "proportions.tsv"):
        for side, col in (("g", "treated"), ("d", "control")):
            n = int(r["n_" + side])
            p = r["percent_" + side]
            options = rounding(n, p)
            any_count = (
                int(events["china", "any"][col]) if r["trial"] == "china" else None
            )
            if r["trial"] == "europe" and ("europe", r["endpoint"]) in events:
                check(
                    int(events["europe", r["endpoint"]][col]) in options,
                    "European summary mismatch",
                )
            if any_count is None:
                result = "no_total_check"
            elif r["endpoint"] == "any":
                result = (
                    "consistent" if any_count in options else "total_does_not_round"
                )
            else:
                result = (
                    "consistent"
                    if any(y <= any_count for y in options)
                    else "exceeds_any_event"
                )
            yield {
                "trial": r["trial"],
                "endpoint": r["endpoint"],
                "arm": side,
                "n": n,
                "percent": p,
                "possible_people": "|".join(map(str, options)),
                "any_affected": any_count if any_count is not None else "",
                "status": result,
            }


def risks(events):
    p_values = [adverse.fisher(*appraise.arms(r)) for r in events.values()]
    for ((study, k), r), p, adj in zip(
        events.items(), p_values, adverse.holm(p_values), strict=True
    ):
        yield dict(
            trial=study,
            endpoint=k,
            **counts.risk(*appraise.arms(r)),
            fisher=p,
            holm=adj,
            source=r["source"],
        )


def cost_scenarios():
    previous = appraise.index(read_csv(PARENT / "records.csv"))
    causes = {
        r["endpoint"]: r
        for r in read_csv(PARENT / "supplement.csv")
        if r["study"] == "gal_stop"
    }
    a, n, b, m = appraise.arms(previous["gal_stop", "nonadherent"])
    x, ng, y, nd = appraise.arms(causes["cost"])
    u, vg, v, vd = appraise.arms(causes["no_assessment"])
    check(n == ng == vg and m == nd == vd and y == 0, "Cost group or denominators")
    check(
        sum(int(t["treated"]) for t in causes.values()) == a
        and sum(int(t["control"]) for t in causes.values()) == b,
        "Reasons do not partition totals",
    )
    for regained in range(x + 1):
        # First preserve the published unfavorable coding for unknown status.
        # Then vary the unassessed people between no and complete adherence.
        diff = 100 * ((a - regained) / n - b / m)
        lo, hi = counts.bounds(a - regained - u, n - u, b - v, m - v, n, m)
        yield {
            "regained": regained,
            "nonadherent_g": a - regained,
            "n_g": n,
            "nonadherent_d": b,
            "n_d": m,
            "all_missing_counted_nonadherent": diff,
            "assessed_only": 100 * ((a - regained - u) / (n - u) - (b - v) / (m - v)),
            "minimum_pp": lo,
            "maximum_pp": hi,
        }


def money(x):
    return str(x.quantize(Decimal(".01"), rounding=ROUND_HALF_UP))


def prices():
    for locale, file, currency in [("US", "us", "USD"), ("England", "england", "GBP")]:
        products = {r["id"]: r for r in read_csv(PARENT / (file + ".csv"))}
        for drug, units in USAGE.items():
            r = products[drug]
            if locale == "US":
                check(r["unit"] == "EA", "Price unit")
                rate = Decimal(r["usd"])
            else:
                check(r["unit"] in ("capsule", "tablet"), "English unit")
                rate = Decimal(r["nic_gbp"]) / Decimal(r["quantity"])
            yield {
                "id": drug,
                "market": locale,
                "currency": currency,
                "units_per_day": units,
                "days_28": money(rate * units * 28),
                "weeks_24": money(rate * units * 168),
                "items": r.get("items", ""),
            }


def presentations(source):
    """Keep the dispensed presentation code separate within each generic equivalent."""
    path = source / "pca.csv"
    (expected,) = [r for r in read_csv(HERE / "markets.csv") if r["file"] == "pca.csv"]
    check(
        market.file_hash(path) == expected["sha256"], "Expected October dispensing data"
    )
    forms = {
        r["bnf_code"]: r for r in read_csv(PARENT / "england.csv") if r["id"] in USAGE
    }
    totals = defaultdict(lambda: [0, Decimal(0), Decimal(0)])
    with path.open(newline="", encoding="latin1") as f:
        for r in csv.DictReader(f):
            group = r["GENERIC_BNF_EQUIVALENT_CODE"]
            if group not in forms:
                continue
            check(
                r["YEAR_MONTH"] == "202610"
                and r["UNIT_OF_MEASURE"] == forms[group]["unit"]
                and r["GENERIC_BNF_EQUIVALENT_NAME"] == forms[group]["name"],
                "Different dispensing units",
            )
            cells = totals[
                group, r["BNF_PRESENTATION_CODE"], r["BNF_PRESENTATION_NAME"]
            ]
            cells[0] += int(r["ITEMS"])
            cells[1] += Decimal(r["TOTAL_QUANTITY"])
            cells[2] += Decimal(r["NIC"])
    rows = []
    for (group, code, name), (n, qty, amount) in sorted(totals.items()):
        check(n > 0 and qty > 0 and amount > 0, "Nonpositive total")
        key = forms[group]["id"]
        rate = amount / qty
        rows.append(
            {
                "id": key,
                "presentation_code": code,
                "description": name,
                "unit": forms[group]["unit"],
                "items": n,
                "quantity": qty,
                "nic_gbp": money(amount),
                "gbp_per_unit": f"{rate:.6f}",
                "days_28": money(28 * USAGE[key] * rate),
                "weeks_24": money(168 * USAGE[key] * rate),
            }
        )
    check_presentation_totals(rows)
    return rows


def check_presentation_totals(rows):
    check(
        len({r["presentation_code"] for r in rows}) == len(rows),
        "Duplicate presentation",
    )
    check({r["id"] for r in rows} == set(USAGE), "Missing presentation")
    for r in read_csv(PARENT / "england.csv"):
        if r["id"] not in USAGE:
            continue
        parts = [a for a in rows if a["id"] == r["id"]]
        for k in ("items", "quantity", "nic_gbp"):
            check(
                sum(Decimal(a[k]) for a in parts) == Decimal(r[k]),
                "Check presentation totals in " + k,
            )
        for a in parts:
            rate = Decimal(a["nic_gbp"]) / Decimal(a["quantity"])
            check(
                a["unit"] == r["unit"]
                and a["gbp_per_unit"] == f"{rate:.6f}"
                and a["days_28"] == money(28 * USAGE[a["id"]] * rate)
                and a["weeks_24"] == money(168 * USAGE[a["id"]] * rate),
                "Check presentation units",
            )


def run(folder):
    data = index()
    originals = extract.tsv(FOLDER / "events.tsv")
    events = {(r["trial"], r["endpoint"]): r for r in originals}
    check(len(events) == len(originals) == 40, "Repeated event")
    flow = list(uk_counts(events))
    for name, rows in [
        ("uk_rates", flow),
        ("uk_sensitivity", uk_tipping(data, flow)),
        ("contrasts", visit_contrasts(data)),
        ("bristol", bristol(data)),
        ("paired", paired(data)),
        ("missing", unobserved(data, events)),
        ("rounding", proportions(events)),
        ("risks", risks(events)),
        ("cost", cost_scenarios()),
        ("prices", prices()),
    ]:
        save_csv(folder / (name + ".csv"), [adverse.report(r) for r in rows])
    print(
        "Direct comparisons, missing measurements, cost scenarios and safety rates calculated"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=FOLDER)
    p.add_argument(
        "--source", type=Path, help="Optional directory containing the dated pca.csv"
    )
    a = p.parse_args()
    run(a.tables)
    if a.source:
        save_csv(a.tables / "presentations.csv", presentations(a.source))

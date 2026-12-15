"""Retain reported comparisons and show uncertainty when only group summaries exist."""

import argparse
import math

from scipy.stats import t

from mapping import HERE, STUDY, check_sources, read, write


def interval(change, a, b, na, nb):
    """Welch limits for two independent arms, given within-arm variances."""
    if min(na, nb) < 2 or min(a, b) < 0 or max(a, b) == 0:
        raise ValueError("Cannot estimate the interval")
    u, v = a / na, b / nb
    df = (u + v) ** 2 / (u * u / (na - 1) + v * v / (nb - 1))
    margin = t.ppf(0.975, df) * math.sqrt(u + v)
    return change - margin, change + margin


def number(x):
    return format(x, ".10g")


def summarize():
    specs = read(HERE / "extract.csv")
    values = read(HERE / "values.csv")
    for s, r in zip(specs, values, strict=True):
        for f in ("trial", "measure", "index"):
            assert s[f] == r[f]
        item = {
            k: r[k]
            for k in ("trial", "measure", "type", "units", "active_n", "control_n")
        }
        method = s["method"]
        effect = lo = hi = prob = note = ""
        a, b = float(r["active_value"]), float(r["control_value"])
        if method == "welch":
            assert r["kind"] == "MEAN" and r["dispersion"] == "Standard Deviation"
            effect = number(a - b)
            lo, hi = map(
                number,
                interval(
                    a - b,
                    float(r["active_spread"]) ** 2,
                    float(r["control_spread"]) ** 2,
                    int(r["active_n"]),
                    int(r["control_n"]),
                ),
            )
            prob = r["p"]
            note = "Computed from group means and SDs. Any p value is the registry's."
            if r["trial"] == "NCT03085485":
                note = "Registry sensitivity only. Published visit counts differ and spirometry definitions may differ."
            if r["trial"] == "NCT01286077":
                note = "Myeloma only. Registry units as recorded, no conversion."
        elif method in ("reported", "ratio"):
            effect, lo, hi, prob = (
                r[f] for f in ("reported_value", "lower", "upper", "p")
            )
            assert effect
            if method == "reported":
                assert math.isclose(float(effect), a - b, abs_tol=0.11)
            else:
                assert r["reported_kind"] == "Rate Ratio"
            note = "As reported in the registry"
        elif method == "publication":
            assert r["trial"] == "NCT01005901"
            effect, prob = {"1": ("0.108", "<0.001"), "2": ("1.04", "<0.001")}[
                r["index"]
            ]
            assert math.isclose(float(effect), a - b, abs_tol=0.0011)
            note = "Published GLOW1. Registry means rounded. See PMID 22151296."
        elif method == "combined":
            assert r["reported_kind"] == "OLS Z-statistic"
            prob = r["p"]
            note = "Combined stages for a combination drug. No standalone quinidine contrast."
        elif method in ("baseline", "visit", "raw"):
            note = "See group values only. No reliable change interval from these data."
        else:
            raise ValueError(method)
        yield {
            **item,
            "method": method,
            "effect": effect,
            "lower95": lo,
            "upper95": hi,
            "reported_p": prob,
            "note": note,
        }


def paired():
    """Bound the unadjusted two-arm change analysis when within-person correlation is absent."""
    raw = [r for r in read(HERE / "values.csv") if r["trial"] == "NCT01703117"]
    for i in ("4", "6"):
        before, after = [h for h in raw if h["index"] == i]
        for field in ("active_n", "control_n", "active_group", "control_group"):
            assert before[field] == after[field]
        assert before["dispersion"] == after["dispersion"] == "Standard Deviation"
        for rho in [-1, 0, 0.5, 0.9, 0.95, 0.99, 1]:
            point = {
                "trial": before["trial"],
                "measure": after["measure"],
                "assumed_correlation": rho,
            }
            parts = []
            for arm in ("active", "control"):
                base, final = [float(r[arm + "_value"]) for r in (before, after)]
                first, last = [float(r[arm + "_spread"]) for r in (before, after)]
                # At correlation +1 each group achieves its smallest possible change variance.
                variance = (first - last) ** 2 + 2 * (1 - rho) * first * last
                n = int(before[arm + "_n"])
                parts.append((final - base, n, variance))
                point[arm + "_n"] = n
                point[arm + "_change"] = number(final - base)
            (a, n1, u), (b, n2, v) = parts
            low, high = interval(a - b, u, v, n1, n2)
            # 1.96 is smaller than the 97.5th percentile of every finite t distribution here.
            # If even that shorter interval covers zero at both variance minima, all Welch intervals do.
            lower_bound = 1.96 * math.sqrt(u / n1 + v / n2)
            yield {
                **point,
                "difference": number(a - b),
                "lower95": number(low),
                "upper95": number(high),
                "minimum_margin_at_assumption": number(lower_bound),
            }


def run(check):
    check_sources()
    write("effects.csv", summarize(), check)
    if STUDY == "alz":
        write("within_person.csv", paired(), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)

"""Apply the same two-level comparison to closed ranges of study-specific exposure."""

import argparse
import math
import re
import sys

from screen import ITEM, MEANS, convert, idx, reported, unit_name
from thresholds import ROOT, export, index, number, read

sys.path.insert(0, str(ROOT / "what_changes"))
import replay as prev

CLASS_N = {"NCT01562275", "NCT01808326", "NCT01563055", "NCT00784368"}
PARAMS = ("name", "trial", "outcome")


def key(r):
    return idx(r, PARAMS)


def unique(rr, f):
    out = {f(t): t for t in rr}
    if len(rr) != len(out):
        raise ValueError("duplicate entry")
    return out


def denominator(r):
    if r["trial"] in CLASS_N:
        s = re.search(r"\bn\s*=\s*(\d+(?:,\d+)*)", r["period"])
        if not s:
            raise ValueError(r)
        ns = [int(k) for k in s[1].split(",")]
        h = int(r["arm"][2:])
        n = ns[h]
        if r["block_n"] and int(r["block_n"]) != n:
            raise ValueError("conflicting n")
        if n > int(r["total_n"]):
            raise ValueError("too many in visit")
        return n, "label"
    if r["block_n"]:
        return int(r["block_n"]), "class"
    return int(r["total_n"]), "outcome"


def validate(r, plan, target):
    if not (
        r["summary"] in MEANS
        and re.fullmatch(r"\d+ Years?", r["earliest"])
        and int(r["earliest"].split()[0]) >= 18
    ):
        raise ValueError("age or statistic")
    if plan["route"] not in target["routes"].split("|") and plan["review"] != "limit":
        raise ValueError("route")
    if plan["matrix"] not in {"serum", "plasma"}:
        raise ValueError("specimen")
    if plan["matrix"] not in r["matrix_term"].split("|") and not (
        r["trial"] == "NCT00925782" and plan["source"].endswith("#page=55")
    ):
        raise ValueError("specimen source")
    if r["trial"] == "NCT01562275" and not r["period"].startswith("Cobimetinib "):
        raise ValueError("wrong drug")
    if r["trial"] == "NCT03932331" and not r["period"].endswith("Acalabrutinib"):
        raise ValueError("metabolite")
    if r["trial"] == "NCT04072952" and not r["period"].startswith("Palbociclib:"):
        raise ValueError("other drug")
    if r["trial"] in ("NCT01093794", "NCT02956044") and not r["period"].startswith(
        "Metformin "
    ):
        raise ValueError("other drug")
    if r["trial"] == "NCT01808326" and not r["period"].startswith("Cmax,"):
        raise ValueError("not peak")
    if target["form"] == "identity":
        raise ValueError("identity")


def special(r, plan, n):
    if (r["trial"] == "NCT04318535" and r["arm"] == "OG001") or "dose normalized" in r[
        "arm_label"
    ].lower():
        return "scaled dose"
    if not reported(r["reported"]):
        return "no number"
    if n < 2:
        return "one person" if n == 1 else "no contributors"
    if r["trial"] == "NCT01808326" and r["block"] == "1":
        return "conflicting first visit"
    return plan["review"]


def reviewed():
    targets = index(read("targets.csv"))
    out = unique(read("outcomes.csv.gz"), idx)
    plan = unique(read("review.csv"), key)
    checks = unique(read("audit.csv"), key)
    bindings = index(read("binding.csv"), "name")
    todo = {key(r) for r in read("screen.csv.gz") if r["at_low"] == "two"}
    if set(checks) != todo or any(
        (p in plan) != (v["review"] == "inspect groups") for p, v in checks.items()
    ):
        raise ValueError("review coverage")
    all_rows = []
    seen = set()
    for g in read("groups.csv.gz"):
        t = targets[g["key"]]
        r = {**out[idx(g)], **g, "name": t["name"]}
        if key(r) not in plan:
            continue
        p = plan[key(r)]
        match = p["blocks"] == "all" or g["block"] in p["blocks"].split("|")
        reason = "different measurement"
        n = by = total = lo = hi = u = low = high = mass_test = ci_low = ci_high = None
        if match:
            validate(r, p, t)
            seen.add(key(r))
            n, by = denominator(r)
            reason = special(r, p, n)
            if reason not in {"scaled dose", "no number", "no contributors"}:
                u = unit_name(r["unit"])
                total = convert(reported(r["reported"]), u, float(t["mass"]))
                b = bindings[r["name"]]
                low, high = float(b["free_low"]), float(b["free_high"])
                if not 0 <= low <= high <= 1:
                    raise ValueError("binding")
                lo, hi = total * low, total * high
                if r["dispersion"] == "95% Confidence Interval" and all(
                    reported(r[x]) is not None for x in ("lower", "upper")
                ):
                    ci_low = convert(reported(r["lower"]), u, float(t["mass"])) * low
                    ci_high = convert(reported(r["upper"]), u, float(t["mass"])) * high
                    if not (0 <= ci_low <= lo <= hi <= ci_high):
                        raise ValueError("confidence limits")
                if r["name"] == "metformin":
                    # Same mass concentration if expressed as hydrochloride rather than parent.
                    mass_test = convert(reported(r["reported"]), u, 165.63)
        one = number(t["first"])
        two = number(t["pair"])
        if not one or (two is not None and two < 2 * one):
            raise ValueError("lab thresholds")
        all_rows.append(
            dict(
                **{
                    k: r[k]
                    for k in (
                        "name",
                        *ITEM,
                        "arm_label",
                        "period",
                        "level",
                        "window",
                        "healthy",
                        "summary",
                        "dispersion",
                        "spread",
                        "lower",
                        "upper",
                        "reported",
                        "unit",
                        "total_n",
                        "block_n",
                    )
                },
                use=reason,
                n=n,
                n_source=by,
                matrix=p["matrix"] if match else "",
                route=p["route"] if match else "",
                unit_code=u,
                total=total,
                fraction_min=low,
                fraction_max=high,
                free_min=lo,
                free_max=hi,
                as_salt=mass_test,
                lower95=ci_low,
                upper95=ci_high,
                first=one,
                pair=two,
                fraction_for_pair=(two / total if total and two else None),
                url=p["url"],
            )
        )
    if set(plan) != seen:
        raise ValueError("missing outcome")
    return all_rows


def evaluate(levels, lo, hi):
    if not math.isfinite(hi) or not 0 <= lo <= hi:
        raise ValueError("limits")
    cuts = sorted({lo, *[a for a in levels if lo < a <= hi]})
    for lim in cuts:
        d = sorted(x for x in levels if x <= lim)
        h = levels[d[-1]] if d else None
        low = max((x for x in d if x <= d[-1] / 2), default=None)
        l = levels[low] if low else None
        rec = {
            "boundary": lim,
            "high": (h.dose if h else None),
            "low": low,
            "high_score": h.score if h else None,
            "high_pg": h.pg_score if h else None,
            "low_score": l.score if l else None,
            "low_pg": l.pg_score if l else None,
            "high_plates": h.plates if h else None,
            "low_plates": l.plates if l else None,
            "high_growth": h.growth if h else None,
            "low_growth": l.growth if l else None,
        }
        for v in ("direct", "particle", "agree"):
            rec[v] = prev.verdict(h, l, v) if l else ("one" if h else "none")
        rec.update(
            high_direct=h.direct if h else None,
            high_particle=h.particle if h else None,
            low_direct=l.direct if l else None,
            low_particle=l.particle if l else None,
        )
        yield rec


def assess(levels, lo, hi):
    rr = list(evaluate(levels, lo, hi))
    pairs = [r for r in rr if r["low"]]
    if not pairs:
        return "one" if rr[0]["high"] else "none"
    if not rr[0]["low"]:
        return "depends"
    if len(pairs) != len(rr):
        raise ValueError("lost a pair")
    return "pair"


def package(data, raw):
    rows = []
    windows = []
    for r in raw:
        if r["total"] is None:
            continue
        k = r["key"]
        lo = r["free_min"]
        hi = r["free_max"]
        t = r["total"]
        subject = {
            f: r[f]
            for f in (
                "name",
                *ITEM,
                "use",
                "n",
                "total",
                "free_min",
                "free_max",
                "first",
                "pair",
            )
        }
        if not 0 <= lo <= hi <= t:
            raise ValueError("free exceeds total")
        for view in ("profile", "wells"):
            d = data[view, k]
            intervals = list(prev.select_intervals(d))
            if view == "profile" and (
                min(d) != r["first"]
                or (intervals[0][0] if intervals else None) != r["pair"]
            ):
                raise ValueError("first and pair changed")
            for tag, a, b in [
                ("range", lo, hi),
                ("half", lo * 0.5, lo * 0.5),
                ("total", t, t),
                ("salt", r["as_salt"], r["as_salt"]),
                ("lower95", r["lower95"], r["lower95"]),
                ("upper95", r["upper95"], r["upper95"]),
            ]:
                if a is None:
                    continue
                w = list(evaluate(d, a, b))
                for v in w:
                    if v["low"] and not any(
                        (v["high"], v["low"]) == (x, y) and x <= v["boundary"] < u
                        for x, y, u in intervals
                    ):
                        raise ValueError("selection rule")
                    windows.append(
                        dict(
                            **{f: r[f] for f in ("name", *ITEM)},
                            use=r["use"],
                            view=view,
                            scenario=tag,
                            **v,
                        )
                    )
                value = assess(d, a, b)
                if (
                    value == "pair"
                    and view == "profile"
                    and (not r["pair"] or a < r["pair"])
                ):
                    raise ValueError("coverage")
                q = dict(
                    **subject,
                    view=view,
                    scenario=tag,
                    coverage=value,
                    first_covered=bool(w[0]["high"]),
                    possible=bool(w[-1]["low"]),
                    both_plates=value == "pair"
                    and all(min(v["high_plates"], v["low_plates"]) >= 2 for v in w),
                    same_pair=value == "pair" and len(w) == 1,
                    any_gene=any(
                        v["low"] and v["low_direct"] and v["high_direct"] for v in w
                    ),
                    any_pg=any(
                        v["low"] and v["low_particle"] and v["high_particle"] for v in w
                    ),
                    meet=any(v["agree"] == prev.POSSIBLE for v in w),
                    summary=" | ".join(sorted({v["agree"] for v in w})),
                    direct_miss=value == "pair"
                    and all(v["direct"] == prev.FAIL for v in w),
                    particle_miss=value == "pair"
                    and all(v["particle"] == prev.FAIL for v in w),
                    both_miss=value == "pair"
                    and all(v["direct"] == v["particle"] == prev.FAIL for v in w),
                )
                rows.append(q)
    return rows, windows


def run(write=False):
    _now, data = prev.inputs()
    raw = reviewed()
    export("readings.csv", raw, write)
    a, b = package(data, raw)
    export("windows.csv.gz", b, write)
    export("covered.csv.gz", a, write)
    print(prev.STUDY, len(raw), len(a), len(b))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)

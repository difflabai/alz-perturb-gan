"""One group count per outcome, then correlated contrasts within the trial."""

import argparse
import math
import sys
from itertools import groupby
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trial_events"))
from collect_counts import read
from match_arms import flat

from assign import HERE, ROOT, dictionary, norm, rows, save, setup


def interval(a, n, b, m, tests=1):
    if not (0 <= a <= n and 0 <= b <= m and n > 0 and m > 0 and tests >= 1):
        raise ValueError("Invalid counts")
    z = NormalDist().inv_cdf(1 - 0.025 / tests)

    def limits(x, k):
        p = x / k
        mid = (p + z * z / (2 * k)) / (1 + z * z / k)
        w = z * math.sqrt(p * (1 - p) / k + z * z / (4 * k * k)) / (1 + z * z / k)
        return mid - w, mid + w

    p, q = a / n, b / m
    l, u = limits(a, n)
    x, y = limits(b, m)
    return p - q, p - q - math.hypot(p - l, y - q), p - q + math.hypot(u - p, q - x)


def source(cache, r, terms):
    h = r[0]
    n = h["trial"]
    z, sha = read(cache, n)
    p = z["protocolSection"]
    assert p["identificationModule"]["nctId"] == n
    assert p["statusModule"]["lastUpdatePostDateStruct"]["date"] == h["updated"]
    a = z["resultsSection"]["adverseEventsModule"]
    assert (
        flat(a.get("timeFrame", "")) == h["time"]
        and str(a.get("frequencyThreshold", "")) == h["threshold"]
    )
    groups = [v["group"] for v in r]
    g = {v["id"]: v for v in a["eventGroups"]}
    assert len(groups) == len(a["eventGroups"]) and set(groups) == set(g)
    for v in r:
        assert flat(g[v["group"]]["title"]) == v["label"]
    counts = []

    def add(endpoint, i, t, term, num, at, events="", collect=""):
        counts.append(
            {
                "trial": n,
                "group": i,
                "endpoint": endpoint,
                "index": t,
                "term": term,
                "assessment": collect,
                "affected": num,
                "at_risk": at,
                "events": events,
            }
        )

    for stem, out in [("serious", "serious total"), ("deaths", "deaths")]:
        for i in groups:
            add(
                out,
                i,
                "",
                "",
                g[i].get(stem + "NumAffected", ""),
                g[i].get(stem + "NumAtRisk", ""),
            )
    for src, out in [("seriousEvents", "serious term"), ("otherEvents", "other term")]:
        active = []
        for j, e in enumerate(a.get(src, []), 1):
            term = flat(e.get("term", ""))
            if norm(term) not in terms:
                continue
            active.append(term)
            stats = e.get("stats", [])
            m = {v["groupId"]: v for v in stats}
            assert len(m) == len(stats) and not set(m) - set(g)
            for i in groups:
                t = m.get(i, {})
                add(
                    out,
                    i,
                    j,
                    term,
                    t.get("numAffected", ""),
                    t.get("numAtRisk", ""),
                    t.get("numEvents", ""),
                    e.get("assessmentType", ""),
                )
        assert " | ".join(active) == h[src]
    # For the named Parkinson's trial reconcile paper event totals with people.
    counted = []
    if n == "NCT02954978":
        for j, e in enumerate(a["seriousEvents"], 1):
            for t in e["stats"]:
                counted.append(
                    {
                        "trial": n,
                        "group": t["groupId"],
                        "position": j,
                        "term": e["term"],
                        "events": t.get("numEvents", ""),
                        "affected": t["numAffected"],
                        "at_risk": t["numAtRisk"],
                    }
                )
    return counts, {"trial": n, "sha256": sha}, counted


def valid(x, h):
    if any(t[f] == "" for t in x for f in ["affected", "at_risk"]):
        return "missing count"
    if any(int(t["at_risk"]) <= 0 for t in x):
        return "empty group"
    if any(not (0 <= int(t["affected"]) <= int(t["at_risk"])) for t in x):
        return "invalid count"
    if (
        h["enrollment_type"] == "ACTUAL"
        and h["enrollment"]
        and sum(int(t["at_risk"]) for t in x) > int(h["enrollment"])
    ):
        return "exceeds enrollment"
    return "compared"


def contrasts(arms, values):
    if [w["group"] for w in arms] != [t["group"] for t in values]:
        raise ValueError("Missing events or repeated control")
    if len(arms) < 3 or any(int(x["position"]) != j for j, x in enumerate(arms)):
        raise ValueError("Unordered groups")
    amounts = [float(x["mg"]) for x in arms[1:]]
    if arms[0]["mg"] or min(amounts) <= 0 or amounts != sorted(set(amounts)):
        raise ValueError("Not distinct doses")
    v = values[0]
    h = arms[0]
    status = valid(values, h)
    pairs = [(i, 0) for i in range(1, len(arms))] + [(len(arms) - 1, 1)]
    for left, right in pairs:
        row = {
            "name": h["name"],
            "key": h["key"],
            "trial": h["trial"],
            "endpoint": v["endpoint"],
            "term": v["term"],
            "index": v["index"],
            "comparison": "high vs low" if right else "vs placebo",
            "planned_tests": len(pairs),
            "status": status,
        }
        for k, t in [("first", left), ("second", right)]:
            row[k + "_group"] = arms[t]["group"]
            row[k + "_label"] = arms[t]["label"]
            row[k + "_mg"] = arms[t]["mg"]
            row[k + "_count"] = values[t]["affected"]
            row[k + "_n"] = values[t]["at_risk"]
        stats = [
            "first_pct",
            "second_pct",
            "difference_pp",
            "lower",
            "upper",
            "simultaneous_lower",
            "simultaneous_upper",
        ]
        if status == "compared":
            a, n, b, m = (
                int(row[k])
                for k in ["first_count", "first_n", "second_count", "second_n"]
            )
            delta, lo, hi = interval(a, n, b, m)
            _, L, U = interval(a, n, b, m, len(pairs))
            row.update(
                zip(
                    stats,
                    [round(y * 100, 6) for y in (a / n, b / m, delta, lo, hi, L, U)],
                )
            )
        else:
            row.update({k: "" for k in stats})
        yield dict(
            **row,
            conditions=h["conditions"],
            time=h["time"],
            threshold=h["threshold"] if v["endpoint"] == "other term" else "",
            target_label=h["target"],
            link=h["url"],
        )


def aggregate(out):
    reg = rows(ROOT / "trial_events/medicines.csv")
    old = {v["Drug ID"]: v for v in rows(ROOT / "trial_events/lookup.csv")}
    by = []
    only = [
        k for k in out if k["comparison"] == "high vs low" and k["status"] == "compared"
    ]
    for r in reg:
        k = r["key"]
        active = [t for t in only if t["key"] == k]
        totals = {t["trial"] for t in active if t["endpoint"] == "serious total"}
        terms = {t["trial"] for t in active if "term" in t["endpoint"]}
        before = set(filter(None, r["serious_ids"].split("|")))
        oldterms = set(filter(None, r["either_term_ids"].split("|")))
        prior = set(filter(None, old[k]["Earlier trial IDs"].split("|")))
        if (totals & before) or (terms & oldterms):
            raise ValueError("Overlapping study")
        by.append(
            {
                "name": r["name"],
                "key": k,
                "lab": r["lab"],
                "missing": int(r["missing_lab"]),
                "plan": int(r["planned"]),
                "particle": int(r["particle"]),
                "prior_direct": int(r["prior_direct"]),
                "prior_total": len(before),
                "any_total": len(totals),
                "gain_total": int(not before and bool(totals)),
                "either_total": len(totals | before),
                "previous_terms": len(oldterms),
                "prior_terms": len(oldterms | prior),
                "searched_terms": len(terms),
                "gain_two": int(not oldterms and bool(terms)),
                "gain_all": int(not (oldterms | prior) and bool(terms)),
                "all_terms": len(terms | oldterms | prior),
                "trials": "|".join(sorted(totals)),
                "term_trials": "|".join(sorted(terms)),
            }
        )
    return by


def summary(by):
    out = []
    for name, b in [
        ("all", by),
        ("missing", [t for t in by if t["missing"]]),
        ("plans", [t for t in by if t["plan"]]),
        ("first ParticleGAN lists", [t for t in by if t["particle"]]),
    ]:
        fields = [
            "prior_total",
            "any_total",
            "gain_total",
            "either_total",
            "previous_terms",
            "prior_terms",
            "searched_terms",
            "gain_two",
            "gain_all",
            "all_terms",
        ]
        out.append(
            dict(
                panel=name,
                n=len(b),
                **{k: sum(int(t[k] > 0) for t in b) for k in fields},
            )
        )
    return out


def replay(cache, check):
    d = setup()[0]
    terms = dictionary(d)
    by_trial = {
        n: list(v)
        for n, v in groupby(rows(HERE / "arms.csv"), key=lambda t: t["trial"])
    }
    if cache:
        stored = []
        sources = []
        all_terms = []
        for n, r in by_trial.items():
            raw, sha, labels = source(cache, r, terms)
            stored.extend(raw)
            sources.append(sha)
            all_terms.extend(labels)
        save("counts.csv", stored, check)
        save("sources.csv", sources, check)
        if all_terms:
            save("parkinson_events.csv", all_terms, check)
    elif not check:
        raise ValueError("Point to the dated results to build")
    assert list(by_trial) == [t["trial"] for t in rows(HERE / "sources.csv")]
    out = []
    seen = set()
    for (n, category, index), x in groupby(
        rows(HERE / "counts.csv"), lambda t: (t["trial"], t["endpoint"], t["index"])
    ):
        vs = list(x)
        if (n, category, index) in seen or len({t["term"] for t in vs}) != 1:
            raise ValueError("Repeated event")
        seen.add((n, category, index))
        if "term" in category:
            assert norm(vs[0]["term"]) in terms
        out.extend(contrasts(by_trial[n], vs))
    for label in ["serious total", "deaths"]:
        assert {n for n, cat, i in seen if cat == label} == set(by_trial)
    save("results.csv", out, check)
    by = aggregate(out)
    save("medicines.csv", by, check)
    save("coverage.csv", summary(by), check)
    print(d, len(out), len(by_trial), summary(by)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    replay(a.cache, a.check)

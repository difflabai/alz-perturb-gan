"""Calculate participant contrasts from the frozen registry event reports."""

import argparse
import re
from math import hypot
from pathlib import Path
from statistics import NormalDist

from collect_counts import read
from match_arms import HERE, ROOT, dictionary, flat, norm, rows, setup, write

Z = NormalDist().inv_cdf(0.975)


def wilson(a, n):
    p = a / n
    d = 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / d
    span = Z * (p * (1 - p) / n + Z**2 / (4 * n * n)) ** 0.5 / d
    return max(0, center - span), min(1, center + span)


def interval(a, n, b, m):
    if not (n > 0 and m > 0 and 0 <= a <= n and 0 <= b <= m):
        raise ValueError("Implausible count")
    lo, hi = wilson(a, n)
    x, y = wilson(b, m)
    p, q = a / n, b / m
    delta = p - q
    return delta, delta - hypot(p - lo, y - q), delta + hypot(hi - p, q - x)


def duration(v):
    x = flat(v.lower().strip(" ."))
    m = re.fullmatch(
        r"(?:(?:for|baseline to|baseline through) )?(\d+(?:\.\d+)?) (day|week|month|year)s?",
        x,
    )
    if m:
        n, unit = m.groups()
    else:
        m = re.fullmatch(r"baseline (?:to|through) (week|month) (\d+)", x)
        if not m:
            return ""
        unit, n = m.groups()
    return int(float(n) >= {"day": 168, "week": 24, "month": 6, "year": 1}[unit])


def retrieve(directory, r, study):
    n = r["trial"]
    z, sha = read(directory, n)
    p = z["protocolSection"]
    assert p["identificationModule"]["nctId"] == n
    assert p["statusModule"]["lastUpdatePostDateStruct"]["date"] == r["updated"]
    a = z["resultsSection"]["adverseEventsModule"]
    assert (
        flat(a.get("timeFrame", "")) == r["window"]
        and str(a.get("frequencyThreshold", "")) == r["threshold"]
    )
    groups = [r["active"], r["control"]]
    g = {t["id"]: t for t in a["eventGroups"]}
    assert len(a["eventGroups"]) == 2 and set(g) == set(groups)
    assert all(flat(g[r[f]]["title"]) == r[f + "_label"] for f in ("active", "control"))
    labels = dictionary(study)
    results = []
    for endpoint, stem in [("serious total", "serious"), ("deaths", "deaths")]:
        data = []
        for i in groups:
            data.extend(
                g[i].get(stem + "Num" + suffix, "") for suffix in ("Affected", "AtRisk")
            )
        results.append(record(r, endpoint, *data))
    for module, endpoint in [
        ("seriousEvents", "serious term"),
        ("otherEvents", "other term"),
    ]:
        found = []
        for j, e in enumerate(a.get(module, []), start=1):
            term = flat(e.get("term", ""))
            family = labels.get(norm(term))
            if not family:
                continue
            found.append(term)
            stats = e.get("stats", [])
            m = {t["groupId"]: t for t in stats}
            if len(m) != len(stats) or set(m) - set(groups):
                raise ValueError("Repeated or unrecognized group")
            data = []
            for i in groups:
                data.extend(
                    m.get(i, {}).get(t, "") for t in ("numAffected", "numAtRisk")
                )
            results.append(
                record(
                    r,
                    endpoint,
                    *data,
                    j=j,
                    family=family,
                    term=term,
                    assessment=e.get("assessmentType", ""),
                    organ=e.get("organSystem", ""),
                )
            )
        assert " | ".join(found) == r[module], (n, module)
    return results, {"trial": n, "sha256": sha}


def record(r, endpoint, a, n, b, m, j="", family="", term="", assessment="", organ=""):
    return {
        "name": r["name"],
        "key": r["key"],
        "trial": r["trial"],
        "endpoint": endpoint,
        "term": term,
        "family": family,
        "index": j,
        "assessment": assessment,
        "organ": organ,
        "drug_affected": a,
        "drug_n": n,
        "placebo_affected": b,
        "placebo_n": m,
    }


def compare(r, t):
    c = [
        int(t[f]) if t[f] != "" else None
        for f in ["drug_affected", "drug_n", "placebo_affected", "placebo_n"]
    ]
    a, n, b, m = c
    reason = "compared"
    if None in c:
        reason = "missing number"
    elif n <= 0 or m <= 0:
        reason = "missing group"
    elif not (0 <= a <= n and 0 <= b <= m):
        reason = "invalid count"
    elif (
        r["enrollment_type"] == "ACTUAL"
        and r["enrollment"]
        and n + m > int(r["enrollment"])
    ):
        reason = "exceeds enrollment"
    time = duration(r["window"])
    usable = reason == "compared"
    stats = dict(
        zip(["drug_pct", "placebo_pct", "difference_pp", "low_pp", "high_pp"], [""] * 5)
    )
    if usable:
        stats.update(
            zip(
                stats,
                [round(z * 100, 6) for z in (a / n, b / m, *interval(a, n, b, m))],
            )
        )
    return dict(
        **t,
        status=reason,
        **stats,
        window=r["window"],
        long_window=time,
        long_large=int(usable and time == 1 and min(n, m) >= 100),
        target=r["target"],
        conditions=r["conditions"],
        threshold_pct=r["threshold"] if t["endpoint"] == "other term" else "",
        lab=r["lab"],
        prior_direct=int(int(r["prior_direct"]) > 0),
        follow_up=r["follow_up"],
        drug=r["active_label"],
        placebo=r["control_label"],
        link=r["url"],
    )


def summarize(out, cohort):
    lookup = []
    for r in rows(ROOT / "hidden_measures/medicines.csv"):
        k = r["key"]
        lab = r["lab"]
        group = [v for v in out if v["key"] == k]
        used = [v for v in group if v["status"] == "compared"]
        accepted = [n for n, g in cohort.items() if k == g["key"]]
        assert len(group) >= 2 * len(accepted)
        record = {
            "key": k,
            "name": r["name"],
            "lab": lab,
            "missing_lab": int(lab == "Too little data"),
            "prior_direct": int(int(r["after"]) > 0),
            "planned": int(r["kept"]),
            "on_list": int(bool(r["lists"])),
            "particle": int(
                any(
                    m in {"ParticleGAN", "ParticleGAN 750"}
                    for m in r["lists"].split("|")
                )
            ),
            "matched_trials": len(accepted),
        }
        for f, terms in [
            ("serious", ["serious total"]),
            ("deaths", ["deaths"]),
            ("serious_term", ["serious term"]),
            ("other_term", ["other term"]),
            ("either_term", ["serious term", "other term"]),
        ]:
            v = [t for t in used if t["endpoint"] in terms]
            ids = sorted({t["trial"] for t in v})
            record[f] = len(ids)
            record[f + "_target"] = len({t["trial"] for t in v if t["target"] == "1"})
            record[f + "_long_large"] = len({t["trial"] for t in v if t["long_large"]})
            record[f + "_timed"] = len({t["trial"] for t in v if t["window"]})
            record[f + "_ids"] = "|".join(ids)
        lookup.append(record)
    return lookup


def replay(directory, check):
    d = setup()[0]
    cohort = {r["trial"]: r for r in rows(HERE / "cohort.csv")}
    if directory:
        raw, hashes = [], []
        for r in cohort.values():
            records, manifest = retrieve(directory, r, d)
            raw.extend(records)
            hashes.append(manifest)
        write("source.csv", hashes, check)
        write("counts.csv", raw, check)
    else:
        if not check:
            raise ValueError("Supply the source records to rebuild")
    raw = rows(HERE / "counts.csv")
    assert list(cohort) == [r["trial"] for r in rows(HERE / "source.csv")]
    for endpoint in ["serious total", "deaths"]:
        assert list(cohort) == [r["trial"] for r in raw if r["endpoint"] == endpoint]
    out = []
    for t in raw:
        r = cohort[t["trial"]]
        assert all(t[f] == r[f] for f in ["name", "key"])
        if t["term"]:
            assert t["family"] == dictionary(d)[norm(t["term"])]
        out.append(compare(r, t))
    lookup = summarize(out, cohort)
    write("results.csv", out, check)
    write("medicines.csv", lookup, check)
    print(
        d,
        len(cohort),
        len(out),
        sum(t["status"] == "compared" for t in out),
        sum(t["serious"] > 0 for t in lookup),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    replay(args.directory, args.check)

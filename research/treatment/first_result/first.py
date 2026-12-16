"""Replay early exits without changing any published decision."""

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bounds"))
from resolve import MISS, MIXED, UNKNOWN, audit, profiles, span

OLD = ROOT / "common_levels"
META = json.loads((ROOT / "extended/summary.json").read_text())
THRESHOLD = META["threshold"]
STUDY = META["study"]
SEED = 20261215
LOW = "Lower first"
HIGH = "Higher first"
PG = "ParticleGAN"
REPEAT = "ParticleGAN repeat"
OTHER = "Reordered 251 step 1200"
METHODS = [
    PG,
    REPEAT,
    "Best component",
    "Ridge stack",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Dose trend",
    "Copy 10 µM",
]


def verify():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        val, name = line.split()
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != val:
            raise ValueError(name)
    for folder in ("levels", "repurpose"):
        v = json.loads((ROOT / folder / "freeze.json").read_text())
        if (v["study"], v["release"], v["cutoff"]) != (STUDY, "0.18.1", THRESHOLD):
            raise ValueError("Ranking changed")
        if folder == "levels":
            filename = "predictions.csv.gz"
            if (
                v["inputs"][filename]
                != hashlib.sha256((ROOT / folder / filename).read_bytes()).hexdigest()
            ):
                raise ValueError("Original prediction file changed")


def store(name, rows, check, fields=None):
    text = audit.dump(rows, fields)
    path = HERE / name
    if check:
        if path.read_text() != text:
            raise ValueError("Stale file " + name)
    else:
        path.write_text(text)


def index(rows):
    out = {r["key"]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Duplicate ID")
    return out


def route(high, low, lower_first):
    """A missing measurement never supplies a failure."""
    if high is None or low is None:
        return audit.decide(high, low), 0
    if any(r["outcome"] not in ("fail", "pass") for r in (high, low)):
        return audit.decide(high, low), 0
    first = low if lower_first else high
    if first["outcome"] == "fail":
        return audit.RNA, 1
    return audit.decide(high, low), 0


def partial(choices):
    """Only an invariant observed higher reading counts here."""
    if not choices or any(h is None or l is not None for _, h, l, _ in choices):
        return "different coverage"
    if len({h["dose"] for _, h, _, _ in choices}) != 1:
        return "higher level changes"
    call = choices[0][1]["outcome"]
    return {"fail": "fixed miss", "pass": "gene target met", "unknown": "unknown"}[call]


def audit_pair(ident, window, right, adjusted):
    point, h, l, call = window
    _, ph, pl, pcall = adjusted
    out = dict(
        ident,
        boundary_uM=point,
        higher_uM=h["dose"],
        lower_uM=l["dose"],
        result=call,
        profile_result=pcall,
    )
    if not 0 < l["dose"] * 2 <= h["dose"] <= right or (h["dose"], l["dose"]) != (
        ph["dose"],
        pl["dose"],
    ):
        raise ValueError("Pair mismatch")
    for prefix, a, b, ref in [("", h, l, call), ("profile_", ph, pl, pcall)]:
        for label, lowfirst in [("lower", True), ("higher", False)]:
            answer, saving = route(a, b, lowfirst)
            if answer != ref:
                raise ValueError("Early decision changed")
            out[prefix + label + "_saved"] = saving
    return out


def replay(rows, data):
    alternatives = index(audit.read(ROOT / "clinical_overlap/alternatives.csv"))
    primary = []
    partials = []
    variants = []
    for k, r in rows.items():
        if not r["free_peak_min_uM"]:
            if r["gap"] != "blood" or r["result"] != UNKNOWN:
                raise ValueError("Missing exposure")
            continue
        ident = {"key": k, "name": r["name"], "verdict": r["result"]}
        left, right = map(float, [r["free_peak_min_uM"], r["free_peak_max_uM"]])
        steps = audit.windows(data[k])
        generated = audit.windows([dict(t, outcome=t["pg"]) for t in data[k]])
        direct = span(steps, left, right)
        adjusted = span(generated, left, right)
        results = {w[3] for w in direct}
        if results != set(r["test_result"].split(" | ")):
            raise ValueError(("Review boundaries", k, results, r["test_result"]))
        if r["result"] in (MISS, MIXED):
            if (r["result"] == MISS) != (results <= {audit.RNA, audit.WARN}):
                raise ValueError("Unresolved original result")
            for i, (w, p) in enumerate(zip(direct, adjusted, strict=True)):
                a = audit_pair(ident, w, right, p)
                a.update(first=int(i == 0), peak_low_uM=left, peak_high_uM=right)
                variants.append(a)
                if i == 0 and r["result"] == MISS:
                    primary.append(a)
        if r["gap"] not in {"single", "close"}:
            continue
        if results != {audit.ONE}:
            raise ValueError("Unexpected gap")
        extra = alternatives.get(k)
        end = float(extra["alternative"]) if extra else left
        extended = (
            partial(span(steps, min(left, end), max(right, end))) if extra else ""
        )
        h = direct[0][1]
        partials.append(
            dict(
                ident,
                gap=r["gap"],
                peak_low_uM=left,
                peak_high_uM=right,
                higher_uM=h["dose"],
                gene_score=h["score"],
                gene_cutoff=THRESHOLD,
                profiles=h["records"],
                higher_growth=h["growth"],
                current=partial(direct),
                profile_check=partial(adjusted),
                second_peak_uM=end if extra else "",
                both_estimates=extended,
            )
        )
    if len(primary) != sum(r["result"] == MISS for r in rows.values()):
        raise ValueError("Miss count changed")
    return primary, partials, variants


def schedule(rows, data, partials, folder=OLD):
    out = []
    for k, r in index(audit.read(folder / "measurements.csv")).items():
        if (
            rows[k]["result"] != UNKNOWN
            or r["name"] != rows[k]["name"]
            or r["study"] != STUDY
        ):
            raise ValueError("Wrong comparison")
        low = float(r["low_gene_uM"])
        high = float(r["high_gene_uM"])
        needed = {float(d) for d in r["selected_missing_uM"].split("|")}
        to_test = [z for z in (low, high) if z in needed]
        if len(to_test) != len(needed) or len(needed) != int(r["missing_gene_levels"]):
            raise ValueError("Wrong measurement")
        new = [{"dose": d, "outcome": "pass", "growth": "clear"} for d in to_test]
        for _, h, l, result in span(
            audit.windows(data[k] + new),
            float(r["peak_low_uM"]),
            float(r["peak_high_uM"]),
        ):
            if not l or (h["dose"], l["dose"]) != (high, low) or result != audit.PASS:
                raise ValueError("A positive result would not complete this pair")
        if (
            k in partials
            and partials[k]["current"] == "fixed miss"
            and high == partials[k]["higher_uM"]
        ):
            raise ValueError("Would retain a failed reading")
        out.append(
            {
                "key": k,
                "name": r["name"],
                "cell": r["cell"],
                "current_gap": rows[k]["gap"],
                "needed": len(to_test),
                "first_uM": to_test[0],
                "if_gene_target_met_uM": to_test[1] if len(to_test) > 1 else "",
                "existing_uM": next((v for v in [low, high] if v not in needed), ""),
                "sensitivity": r["sensitivity"],
                "both_references_uM": r["stable_missing_uM"],
                "reason": "check limitations first"
                if len(to_test) == 1
                else "research only",
            }
        )
    return out


def ranking():
    path = ROOT.parent / "rounds/2026-12-15-products/picks.json"
    meta = json.loads((ROOT / "repurpose/freeze.json").read_text())
    if meta["picks_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Selections changed")
    picks = json.loads(path.read_text())
    ranked = [
        r for r in audit.read(ROOT / "repurpose/rankings.csv") if r["role"] == "listed"
    ]
    for method, sel in picks.items():
        first = [r["key"] for r in sorted(ranked, key=lambda r: -float(r[method]))[:10]]
        if first != sel or len(set(sel)) != 10:
            raise ValueError((method, "ten slots"))
    return {k: set(v) for k, v in picks.items()}, index(ranked)


def difference(left, right, unknown):
    """Bounds for paired successes when all known outcomes are misses."""
    return -len((right - left) & unknown), len((left - right) & unknown)


def bounds(picks, rows, partials, plans):
    unknown = {k for k, r in rows.items() if r["result"] in {UNKNOWN, MIXED}}
    fixed = {k for k, r in partials.items() if r["current"] == "fixed miss"}
    if not fixed <= unknown or {r["result"] for r in rows.values()} - {
        UNKNOWN,
        MIXED,
        MISS,
    }:
        raise ValueError("Check known outcomes")
    limits = []
    by_drug = Counter()
    for reference in (PG, REPEAT):
        x = picks[reference]
        for method, y in picks.items():
            a, b = difference(x, y, unknown)
            c, d = difference(x, y, unknown - fixed)
            diff = x ^ y
            by_drug.update(diff & unknown)
            limits.append(
                {
                    "reference": reference,
                    "comparison": method,
                    "shared": len(x & y),
                    "known_misses": len(y - unknown),
                    "possible": len(y & unknown),
                    "study_dependent": sum(rows[k]["result"] == MIXED for k in y),
                    "low": a,
                    "high": b,
                    "if_fixed_low": c,
                    "if_fixed_high": d,
                    "planned": len(y & plans.keys()),
                    "unshared_planned": len(diff & plans.keys()),
                }
            )
    slots = []
    for k in sorted(set.union(*picks.values())):
        entry = rows[k]
        slots.append(
            {
                "key": k,
                "name": entry["name"],
                "verdict": entry["result"],
                "gap": entry["gap"],
                "in_lists": sum(k in t for t in picks.values()),
                "first_pg": int(k in picks[PG]),
                "repeat_pg": int(k in picks[REPEAT]),
                "unresolved_differences": by_drug[k],
                "fixed_higher": partials.get(k, {}).get("current", ""),
                "plan_needs": plans.get(k, {}).get("needed", ""),
            }
        )
    return limits, slots


def ordering(low_prediction, high_prediction):
    if not all(map(math.isfinite, [low_prediction, high_prediction])):
        raise ValueError("Missing score")
    return low_prediction <= high_prediction


def predictions(primary, ranked):
    import csv

    import numpy as np

    bank = {}
    with gzip.open(ROOT / "levels/predictions.csv.gz", "rt") as f:
        reader = csv.DictReader(f)
        available = reader.fieldnames
        for r in reader:
            if r["role"] != "listed":
                continue
            k = r["key"]
            level = float(r["level"])
            if (
                not 0.01 <= level <= 5
                or (k, level) in bank
                or r["family"] != ranked[k]["family"]
            ):
                raise ValueError("Unmatched masked pair")
            bank[k, level] = r
    methods = [LOW, HIGH, *METHODS]
    if REPEAT not in available:
        if STUDY != "osteo" or OTHER not in available:
            raise ValueError("Missing fit")
        methods.append(OTHER)
    choices = []
    for r in primary:
        k = r["key"]
        low = bank.get((k, r["lower_uM"]))
        high = bank.get((k, r["higher_uM"]))
        if not (low and high):
            continue
        entry = {
            "key": k,
            "name": r["name"],
            "family": low["family"],
            "lower_uM": r["lower_uM"],
            "higher_uM": r["higher_uM"],
            "lower_saved": r["lower_saved"],
            "higher_saved": r["higher_saved"],
            LOW: "lower",
            HIGH: "higher",
        }
        for m in methods[2:]:
            if m not in available:
                entry[m] = "failed fit"
                continue
            a, b = float(low[m]), float(high[m])
            use_lower = ordering(a, b)
            entry[m] = "tie" if a == b else "lower" if use_lower else "higher"
        choices.append(entry)
    families = sorted({c["family"] for c in choices})
    n = len(families)
    if n:
        size = np.array([sum(c["family"] == f for c in choices) for f in families])
        rng = np.random.default_rng(SEED)
        bootstrap = rng.integers(n, size=(5000, n))
        count = size[bootstrap].sum(axis=1)
    results = []
    for m in methods:
        status = "ok" if n else "no matched pairs"
        if m == REPEAT and m not in available:
            status = "failed fit"
        record = {
            "method": m,
            "status": status,
            "pairs": len(choices),
            "families": n,
            "ties": "",
            "lower_first": "",
            "second_saved": "",
            "more_saved": "",
            "fewer_saved": "",
            "delta_per_100": "",
            "low_95": "",
            "high_95": "",
        }
        if n and status == "ok":
            delta = Counter()
            up = down = 0
            for c in choices:
                diff = (c["higher_saved"] - c["lower_saved"]) if c[m] == "higher" else 0
                up += int(diff > 0)
                down += int(diff < 0)
                delta[c["family"]] += diff
            totals = np.array([delta[f] for f in families])
            effect = 100 * totals[bootstrap].sum(axis=1) / count
            lower, upper = np.quantile(effect, [0.025, 0.975])
            record.update(
                ties=sum(c[m] == "tie" for c in choices),
                lower_first=sum(c[m] != "higher" for c in choices),
                second_saved=sum(c["lower_saved"] for c in choices) + up - down,
                more_saved=up,
                fewer_saved=down,
                delta_per_100=100 * (up - down) / len(choices),
                low_95=lower,
                high_95=upper,
            )
        results.append(record)
    return (
        results,
        choices,
        [
            "key",
            "name",
            "family",
            "lower_uM",
            "higher_uM",
            "lower_saved",
            "higher_saved",
            *methods,
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    verify()
    rows = index(audit.read(OLD / "current.csv"))
    data = profiles()
    primary, partial_rows, variants = replay(rows, data)
    partials = index(partial_rows)
    plans = schedule(rows, data, partials)
    picks, ranked = ranking()
    limits, slots = bounds(picks, rows, partials, index(plans))
    for r in plans:
        k = r["key"]
        r.update(
            early_lists=sum(k in keys for keys in picks.values()),
            first_pg=int(k in picks[PG]),
            repeat_pg=int(k in picks[REPEAT]),
        )
    costs, choices, cols = predictions(primary, ranked)
    store("choices.csv", choices, args.check, cols)
    for filename, values in [
        ("pairs", variants),
        ("partial", partial_rows),
        ("stages", plans),
        ("bounds", limits),
        ("slots", slots),
        ("order", costs),
    ]:
        store(filename + ".csv", values, args.check)
    print(
        STUDY,
        "pairs",
        len(primary),
        "savings",
        *(
            sum(r[key] for r in primary)
            for key in (
                "lower_saved",
                "higher_saved",
                "profile_lower_saved",
                "profile_higher_saved",
            )
        ),
    )
    print(
        "Partial",
        Counter(t["current"] for t in partial_rows),
        "plans",
        len(plans),
        "masked",
        len(choices),
    )


if __name__ == "__main__":
    main()

"""Find direct measurements under other conditions, using no reported values."""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "direct_trials"))
from inventory import TYPES, norm, rows, setup, table

# Match whole words in each title. The named scales need confirmation.
WORDS = {
    "copd": {
        "airflow": r"fev ?1\w*|forced expiratory volume\w*|forced expiratory flow|fev|fev1 fvc|forced vital capacity|\bfvc|spirometr\w*|lung function|pulmonary function|respiratory function",
        "COPD": r"copd|aecopd|chronic obstructive (?:pulmonary|lung|airways?)|emphysema\w*|chronic bronchiti\w*|pulmonary exacerbation\w*|respiratory exacerbation\w*",
        "breathing": r"dyspn(?:o)?ea\w*|breathlessness|shortness of breath|sgrq\w*|st george s respiratory|respiratory quality|respiratory symptoms?|mmrc|breathing difficulty",
        "airway clearance": r"mucociliary|mucus clearance|sputum clearance|airway clearance",
    },
    "osteo": {
        "fracture": r"fractur\w*|vertebral deformit\w*|height loss|loss of height",
        "density": r"\w*bmd\w*|(?:bone|skeletal) (?:mineral |mass )?densit\w*|bone (?:mineral )?(?:mass|content)|osteoporo\w*|osteopen\w*|dxa|dexa|absorptiometr\w*|trabecular bone score|(?:spine|hip|femoral|radius) t scores?|bone strength",
    },
    "alz": {
        "memory": r"memor(?:y|ies|ization|isation)|recall\w*|word list|r?avlt\w*|r?auditory verbal learning|hvlt\w*|delayed recognition|verbal learning|paired associates|logical memory|cvlt\w*",
        "cognition": r"neurocogn\w*|cognit\w*|(?:mini )?mental state exam\w*|mini mental|mmse\w*|moca\w*|adas\w* cog\w*|adascog\w*|digit symbol\w*|dsst|rbans|pacc\w*|trail making|neuropsycholog\w*|executive function\w*|verbal fluency|stroop\w*|mind trial",
        "dementia": r"alzheimer\w*|dementia\w*|mci|cdr sb|cdr sum|cdrsob|adrd|adcs\w*|global deterioration scale",
        "independence": r"activities of daily living|instrumental activit\w* of daily living|adls?|iadls?|functional independence measure|daily function\w*",
    },
}
PATTERNS = {
    d: {name: re.compile(r"\b(?:" + s + r")\b") for name, s in variants.items()}
    for d, variants in WORDS.items()
}


def classify(study, title):
    return [
        name for name, pattern in PATTERNS[study].items() if pattern.search(norm(title))
    ]


def scan_terms(terms):
    # Several registry records can contain the same short name.
    index = defaultdict(set)
    for key, aliases in terms.items():
        for alias in aliases:
            if len(alias) >= 3:
                index[alias].add(key)
    # Token indexing retains overlapping names. Check the full boundary for each candidate.
    start = defaultdict(list)
    for w in index:
        start[w.split()[0]].append(w)

    def match(items):
        found = defaultdict(lambda: defaultdict(set))
        for i in items:
            if i.get("type") not in TYPES:
                continue
            for field, values in (
                ("name", [i["name"]]),
                ("alias", i.get("otherNames", [])),
            ):
                for value in values:
                    part = norm(value)
                    for token in set(part.split()) & start.keys():
                        for w in start[token]:
                            if " " + w + " " in " " + part + " ":
                                for k in index[w]:
                                    found[k][field].add(w)
        for k, f in sorted(found.items()):
            yield (
                k,
                "name" if f.get("name") else "alias",
                "|".join(sorted(set().union(*f.values()))),
            )

    return match


def read_protocols(cache):
    done = set()
    for f in sorted((cache / "protocols").glob("page*.json")):
        page = json.loads(f.read_text())
        if "totalCount" in page:
            total = page["totalCount"]
        for r in page["studies"]:
            assert "resultsSection" not in r and r["hasResults"]
            ps = r["protocolSection"]
            n = ps["identificationModule"]["nctId"]
            if n in done:
                raise ValueError(n)
            done.add(n)
            yield n, ps
    if len(done) != total:
        raise ValueError("Partial snapshot")


def expansion(check):
    # Keep --check a byte-for-byte replay of the original search. Exclude
    # secondary names that also identify another catalogue parent in new work.
    terms = rows(HERE / "aliases.csv")
    if check:
        return terms
    held = {
        (r["key"], r["term"])
        for r in rows(BASE / "available_peaks/collisions.csv")
    }
    if held - {(r["key"], r["term"]) for r in terms}:
        raise ValueError("Refresh name collision checks")
    return [r for r in terms if (r["key"], r["term"]) not in held]


def summarize(cache, check=False):
    d, _, _, terms, _ = setup()
    seeds = {k: set(v) for k, v in terms.items()}
    for r in expansion(check):
        terms[r["key"]].add(r["term"])
    match = scan_terms(terms)
    drugs = {r["key"]: r for r in rows(BASE / "exposure_gaps/current.csv")}
    old = {
        (r["trial"], r["key"]): r for r in rows(BASE / "direct_trials/comparisons.csv")
    }
    groups = []
    protocols = []
    endpoints = []
    for n, ps in read_protocols(cache):
        a = ps.get("armsInterventionsModule", {})
        hits = list(match(a.get("interventions", [])))
        meta = ps["designModule"]
        en = meta.get("enrollmentInfo", {})
        arms = a.get("armGroups", [])
        age = ps.get("eligibilityModule", {}).get("stdAges", [])
        common = {
            "trial": n,
            "enrollment": en.get("count", ""),
            "age": "|".join(age),
            "arms": len(arms),
            "placebo": int(any(x.get("type") == "PLACEBO_COMPARATOR" for x in arms)),
            "mask": meta["designInfo"].get("maskingInfo", {}).get("masking", ""),
            "updated": ps["statusModule"]["lastUpdatePostDateStruct"]["date"],
        }
        protocols.append(
            dict(
                **common,
                protocol_sha256=hashlib.sha256(
                    json.dumps(
                        ps, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                    ).encode()
                ).hexdigest(),
            )
        )
        if not hits:
            continue
        out = []
        for role in ["primary", "secondary"]:
            for i, rec in enumerate(
                ps.get("outcomesModule", {}).get(role + "Outcomes", []), 1
            ):
                codes = classify(d, rec["measure"])
                if codes:
                    out.append(
                        {
                            "trial": n,
                            "kind": role,
                            "position": i,
                            "signal": "|".join(codes),
                            "title": " ".join(rec["measure"].split()),
                        }
                    )
        endpoints.extend(out)
        for key, field, names in hits:
            groups.append(
                dict(
                    **common,
                    usual=int(bool(set(names.split("|")) & seeds[key])),
                    key=key,
                    name=drugs[key]["name"],
                    lab=drugs[key]["result"],
                    field=field,
                    terms=names,
                    earlier_link=int((n, key) in old),
                    earlier_comparison=int(old.get((n, key), {}).get("counted", 0)),
                    primary=sum(r["kind"] == "primary" for r in out),
                    secondary=sum(r["kind"] == "secondary" for r in out),
                    signals="|".join(
                        sorted({c for r in out for c in r["signal"].split("|")})
                    ),
                )
            )
    return d, protocols, groups, endpoints


def pack(rs, fields):
    return table(sorted(rs, key=lambda r: tuple(r[f] for f in fields)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--check", action="store_true")
    arg = parser.parse_args()
    study, pro, links, endpoints = summarize(arg.cache, arg.check)
    import gzip

    for label, result, cols in [
        ("protocols", pro, ["trial"]),
        ("links", links, ["trial", "key"]),
        ("titles", endpoints, ["trial", "kind", "position"]),
    ]:
        path = HERE / (label + ".csv.gz")
        blob = pack(result, cols)
        if arg.check:
            if gzip.decompress(path.read_bytes()) != blob:
                raise ValueError(path)
        else:
            path.write_bytes(gzip.compress(blob, mtime=0))
    print(
        study,
        len(pro),
        len(links),
        len(endpoints),
        len({r["trial"] for r in endpoints}),
        len({r["trial"] for r in links if not r["earlier_link"] and r["signals"]}),
    )


if __name__ == "__main__":
    main()

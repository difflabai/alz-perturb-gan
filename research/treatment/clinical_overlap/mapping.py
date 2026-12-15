"""Map the exact active ingredient to trial metadata. Preserve the original lab verdict."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "extended/summary.json").read_text())["study"]
SCREEN = ROOT / "trial_effects"
URL = "https://clinicaltrials.gov/study/"
IDS = {
    "copd": ["NCT00860938", "NCT01005901", "NCT01332097", "NCT01443845", "NCT03085485"],
    "osteo": ["NCT00609362", "NCT01166958", "NCT01286077", "NCT01387672"],
    "alz": [
        "NCT00708552",
        "NCT01438060",
        "NCT01584440",
        "NCT01703117",
        "NCT02947893",
        "NCT03710642",
        "NCT04464564",
    ],
}


def read(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_sources():
    for entry in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, file = entry.split()
        if hashlib.sha256((HERE / file).read_bytes()).hexdigest() != expected:
            raise ValueError(file)


def write(key, entries, check=False):
    rows = list(entries)
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = HERE / key
    if check:
        if path.read_bytes() != s.getvalue().encode():
            raise ValueError("Mismatch " + key)
    else:
        path.write_text(s.getvalue(), encoding="utf-8")


def trial_record(path, nct):
    raw = path.read_bytes()
    d = json.loads(raw)
    p = d["protocolSection"]
    if p["identificationModule"]["nctId"] != nct:
        raise ValueError("Wrong trial")
    timestamp = p["statusModule"]["lastUpdatePostDateStruct"]["date"]
    return d, timestamp, hashlib.sha256(raw).hexdigest()


def incoming():
    sys.path.insert(
        0, str(Path(os.environ["LUNG"]) / "research/treatment/trial_effects")
    )
    import registry

    all_trials = registry.frame()
    links = all_trials[all_trials.project.eq(STUDY)]
    verified = {r["trial"]: r for r in read(SCREEN / "protocol_hashes.csv.gz")}
    assert set(links.trial) == set(verified)
    panel = {a["key"]: a for a in read(ROOT / "common_levels/current.csv")}
    linked = links[links.parent.isin(panel)]
    for (trial, k), match in linked.groupby(["trial", "parent"], sort=True):
        src = verified[trial]
        d, timestamp, h = trial_record(
            registry.ROOT / "protocol" / (trial + ".json"), trial
        )
        if src["sha256"] != h or src["last_update"] != timestamp:
            raise ValueError("Use the December 11 protocol snapshot for " + trial)
        p = d["protocolSection"]
        design = p.get("designModule", {})
        info = design.get("designInfo", {})
        arms = p.get("armsInterventionsModule", {}).get("armGroups", [])
        randomized = (
            info.get("allocation") == "RANDOMIZED"
            and info.get("interventionModel") == "PARALLEL"
        )
        has_results = d.get("hasResults", False)
        assert str(has_results) == src["results_posted"]
        active = panel[k]
        yield {
            "key": k,
            "name": active["name"],
            "lab": active["result"],
            "gap": active["gap"],
            "new_levels": active["additional_gene_levels"],
            "trial": trial,
            "result_posted": int(has_results),
            "parallel_randomized": int(randomized),
            "included": int(randomized and has_results),
            "enrollment": design.get("enrollmentInfo", {}).get("count", ""),
            "mask": info.get("maskingInfo", {}).get("masking", ""),
            "arms": len(arms),
            "placebo_arms": sum(g.get("type") == "PLACEBO_COMPARATOR" for g in arms),
            "linked_parents": int(links[links.trial.eq(trial)].parent.nunique()),
            "source_ids": "|".join(sorted(set(match.drugId))),
            "stage": "|".join(sorted(set(match.clinicalStage))),
            "previous_screen": src["screen"],
            "updated": timestamp,
            "registry": URL + trial,
        }


def summarize():
    current = read(ROOT / "common_levels/current.csv")
    links = read(HERE / "protocols.csv")
    for r in current:
        group = [p for p in links if p["key"] == r["key"]]
        if not group:
            continue
        keep = {p["trial"] for p in group if p["included"] == "1"}
        if any(p["name"] != r["name"] or p["lab"] != r["result"] for p in group):
            raise ValueError("Panel changed")
        yield {
            "key": r["key"],
            "name": r["name"],
            "result": r["result"],
            "gap": r["gap"],
            "additional_gene_levels": r["additional_gene_levels"],
            "linked_protocols": len(group),
            "with_results": sum(int(p["result_posted"]) for p in group),
            "parallel_with_results": len(keep),
            "trials": "|".join(sorted(keep)),
            "previous_panel": "|".join(
                sorted(p["trial"] for p in group if p["previous_screen"] == "selected")
            ),
            "reviewed_here": "|".join(sorted(keep.intersection(IDS[STUDY]))),
        }


def fetch(cache):
    sys.path.insert(
        0, str(Path(os.environ["LUNG"]) / "research/treatment/trial_effects")
    )
    import registry
    from collect import EFFECTS

    ids = IDS[STUDY]
    missing = registry.fetch(ids, EFFECTS, cache / "records", allow_results=True)
    missing += registry.fetch(ids, registry.CONTEXT, cache / "eligibility")
    if missing:
        raise ValueError(missing)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", action="store_true")
    p.add_argument("--fetch", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    check_sources()
    if args.archive:
        write("protocols.csv", incoming(), args.check)
    if args.fetch:
        fetch(args.fetch)
    write("matched.csv", summarize(), args.check)
    items = read(HERE / "protocols.csv")
    print(STUDY, "protocols", len({p["trial"] for p in items}), "links", len(items))
    use = [p for p in items if p["included"] == "1"]
    for group in [
        use,
        [p for p in use if p["gap"]],
        [p for p in use if p["new_levels"]],
    ]:
        print(
            len(group), len({p["trial"] for p in group}), len({p["key"] for p in group})
        )


if __name__ == "__main__":
    main()

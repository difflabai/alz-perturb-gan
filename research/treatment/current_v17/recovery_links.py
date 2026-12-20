"""Trace selected registry measurements that might describe the same patients."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from recovery import ARCHIVE, HERE, D, P, digest, frozen, read, save

TERMS = (
    r"\b(?:pool(?:ed|ing)|combined data(?:set)?|extension|follow[- ]on|roll[- ]?over)\b"
)


def linked(data, key, roster):
    found = {
        x.upper() for x in re.findall("NCT[0-9]{8}", json.dumps(data), re.IGNORECASE)
    }
    return "|".join(sorted((found & roster) - {key}))


def inspect(cache, registry, check):
    docs = read(ARCHIVE / "reports.csv").set_index("trial", verify_integrity=True)
    protocol = read(ARCHIVE / "protocols.csv").set_index("trial", verify_integrity=True)
    match = read(HERE / "everyday_choices.csv").set_index(
        "trial", verify_integrity=True
    )
    review = (
        read(HERE / "recovery_notes.csv").set_index("trial", verify_integrity=True).note
    )
    titles = protocol.title.duplicated(keep=False)
    trials = frozen()
    all_ids = set(trials.trial)
    logs = []
    for t in trials.itertuples():
        k = t.trial
        a = cache / "outcomes" / (k + ".json")
        b = registry / D / (k + ".json")
        if (
            digest(a) != docs.at[k, "outcomes_sha256"]
            or digest(b) != docs.at[k, "protocol_sha256"]
        ):
            raise ValueError("Source changed for " + k)
        doc = json.loads(a.read_bytes())
        plan = json.loads(b.read_bytes())["protocolSection"]
        current = plan["identificationModule"]
        if (
            current["nctId"] != k
            or doc["protocolSection"]["identificationModule"]["nctId"] != k
            or plan["designModule"]["enrollmentInfo"]["count"] != t.enrolled
        ):
            raise ValueError("Mismatched trial")
        n = int(match.at[k, "result"])
        if n < 1:
            raise ValueError("No selected measure")
        item = doc["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"][n - 1]
        phrases = "|".join(
            sorted(
                {m.lower() for m in re.findall(TERMS, json.dumps(item), re.IGNORECASE)}
            )
        )
        study = linked([plan, doc], k, all_ids)
        measure = linked(item, k, all_ids)
        same = bool(titles[k])
        flagged = bool(study or phrases or same)
        if flagged != (k in review.index):
            raise ValueError("Review linked or duplicate trials for " + k)
        status = plan["statusModule"]
        logs.append(
            {
                "trial": k,
                "drug": t.drug,
                "parent": t.parent,
                "enrolled": t.enrolled,
                "started": status.get("startDateStruct", {}).get("date", ""),
                "completed": status.get("completionDateStruct", {}).get("date", ""),
                "selected_result": n,
                "visit": t.reported,
                "same_title": same,
                "other_record": study,
                "other_in_measure": measure,
                "words": phrases,
                "flag": flagged,
                "note": review.get(k, ""),
                "source": t.registry,
            }
        )
    out = pd.DataFrame(logs)
    if set(review.index) != set(out.loc[out.flag, "trial"]):
        raise ValueError("Unused dependency check")
    save(P / "links.csv", out, check)
    print(D, len(out), out.flag.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("registry", type=Path)
    p.add_argument("--check", action="store_true")
    inspect(**vars(p.parse_args()))

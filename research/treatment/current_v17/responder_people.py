"""Retain flow and event denominators separately. Never pair different people by row number."""

import argparse
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_data as study
    from outside_search import STUDY, rows, save
    from responder_fetch import frozen
    from responder_fetch import study as clinical
    from responder_screen import OUT, SCREEN
require_local(study)
EXTRA = {"copd": [], "osteo": [], "alz": ["NCT00948766", "NCT01399125"]}


def count(n):
    if int(n) < 0 or float(n) != int(n):
        raise ValueError("Invalid participant count")
    return int(n)


def ledger(folder):
    frozen(folder)
    chosen = {x["trial"] for x in study.reviewed()} | set(EXTRA[STUDY])
    screening = rows(SCREEN)
    if not chosen <= {x["trial"] for x in screening}:
        raise ValueError("Unexpected trial")
    events = []
    flow = []
    for name in sorted(chosen):
        s = clinical(folder, name)["resultsSection"]
        report = s.get("adverseEventsModule", {})
        f = s.get("participantFlowModule", {})
        for arm in report.get("eventGroups", []):
            gid = arm["id"]
            base = {
                "trial": name,
                "arm": gid,
                "title": arm["title"],
                "period": report.get("timeFrame", ""),
            }
            for label, key in (("serious", "serious"), ("deaths", "deaths")):
                if key + "NumAffected" in arm and key + "NumAtRisk" in arm:
                    events.append(
                        dict(
                            **base,
                            measure=label,
                            people=count(arm[key + "NumAffected"]),
                            n=count(arm[key + "NumAtRisk"]),
                        )
                    )
            if STUDY == "copd":
                for k in report.get("seriousEvents", []):
                    if k["term"].strip().casefold() != "pneumonia":
                        continue
                    for v in k["stats"]:
                        if (
                            v["groupId"] == gid
                            and "numAffected" in v
                            and "numAtRisk" in v
                        ):
                            events.append(
                                dict(
                                    **base,
                                    measure="serious pneumonia",
                                    people=count(v["numAffected"]),
                                    n=count(v["numAtRisk"]),
                                )
                            )
        for period in f.get("periods", []):
            for arm in f.get("groups", []):
                gid = arm["id"]
                for key, field in [
                    ("milestones", "achievements"),
                    ("dropWithdraws", "reasons"),
                ]:
                    for p in period.get(key, []):
                        if p["type"].upper() not in [
                            "STARTED",
                            "COMPLETED",
                            "NOT COMPLETED",
                            "ADVERSE EVENT",
                            "DEATH",
                        ]:
                            continue
                        for z in p[field]:
                            if z["groupId"] == gid and "numSubjects" in z:
                                flow.append(
                                    {
                                        "trial": name,
                                        "arm": gid,
                                        "title": arm["title"],
                                        "period": period["title"],
                                        "stage": key,
                                        "measure": p["type"],
                                        "people": count(z["numSubjects"]),
                                    }
                                )
    if any(a["people"] > a["n"] for a in events):
        raise ValueError("Over-count")
    return events, flow


def run(folder, check):
    events, flow = ledger(folder)
    for t, records in zip(["events", "flow"], [events, flow], strict=True):
        save(OUT / (t + ".csv"), records, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))

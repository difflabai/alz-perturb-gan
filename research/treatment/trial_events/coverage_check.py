"""Join each medicine to earlier matching labels. Retain older-only results."""

import argparse
from collections import defaultdict

from match_arms import HERE, ROOT, dictionary, norm, rows, setup, write


def lookup(check):
    study = setup()[0]
    terms = dictionary(study)
    old = defaultdict(set)
    for x in rows(ROOT / "other_trials/event_pairs.csv"):
        if x["status"] != "paired" or norm(x["term"]) not in terms:
            continue
        for group in ("with", "control"):
            affected, total = (int(x[group + "_" + v]) for v in ("affected", "at_risk"))
            assert total > 0 and 0 <= affected <= total
        old[x["key"]].add(x["trial"])
    medicines = rows(HERE / "medicines.csv")
    assert set(old) <= {r["key"] for r in medicines}
    out = []
    detail = []
    for r in medicines:
        k = r["key"]
        current = set(filter(None, r["either_term_ids"].split("|")))
        overlap = old[k] & current
        mode = (
            "both"
            if current and old[k]
            else "this search"
            if current
            else "earlier only"
            if old[k]
            else "neither"
        )
        # IDs are trial registrations. One enrollee can appear under several terms.
        out.append(
            {
                "Medicine": r["name"],
                "Lab result": r["lab"],
                "Lab follow-up": int(r["planned"]),
                "Earlier clinical measure": int(r["prior_direct"]),
                "Trials with serious event totals": int(r["serious"]),
                "With time reported": int(r["serious_timed"]),
                "Long and large": int(r["serious_long_large"]),
                "Trials with selected serious events": int(r["serious_term"]),
                "Trials with selected other events": int(r["other_term"]),
                "Distinct trials with selected events": len(current),
                "With matching condition label": int(r["either_term_target"]),
                "Where we found selected events": mode,
                "Earlier trial IDs": "|".join(sorted(old[k])),
                "Current trial IDs": r["either_term_ids"],
                "Distinct trials in either": len(old[k] | current),
                "Shared trials": len(overlap),
                "Drug ID": k,
            }
        )
        detail.append(
            dict(
                **r,
                old=int(bool(old[k])),
                current=int(bool(current)),
                added=int(bool(current) and not old[k]),
                either=int(bool(current or old[k])),
            )
        )
    assert len({x["Drug ID"] for x in out}) == len(medicines)
    write("lookup.csv", out, check)
    summary = []
    for desc, s in [
        ("all", detail),
        ("missing", [r for r in detail if r["missing_lab"] == "1"]),
        (
            "missing without earlier clinical measure",
            [
                r
                for r in detail
                if r["missing_lab"] == "1" and not int(r["prior_direct"])
            ],
        ),
        ("lab plans", [r for r in detail if r["planned"] == "1"]),
        ("top tens", [r for r in detail if r["on_list"] == "1"]),
        ("first ParticleGAN lists", [r for r in detail if r["particle"] == "1"]),
    ]:
        keys = [
            "prior_direct",
            "matched_trials",
            "serious",
            "serious_timed",
            "serious_long_large",
            "serious_target",
            "deaths",
            "serious_term",
            "other_term",
            "either_term_long_large",
            "either_term_target",
            "current",
            "old",
            "added",
            "either",
        ]
        summary.append(
            dict(
                subset=desc,
                medicines=len(s),
                **{k: sum(int(r[k]) > 0 for r in s) for k in keys},
            )
        )
    write("coverage.csv", summary, check)
    print(study, summary[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    lookup(p.parse_args().check)

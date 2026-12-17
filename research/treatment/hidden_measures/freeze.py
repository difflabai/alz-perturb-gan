"""Freeze outcome group pairs before retrieving their aggregate values."""

import argparse
from collections import Counter
from pathlib import Path

from directory import outcomes
from scan import read, save, setup, sha
from triage import load


def default(r, a):
    if r["stage"] == "not reported":
        return "not posted"
    if int(r["groups"]) < 2:
        return "fewer than two groups"
    if r["known"] == "True":
        return "earlier title rule"
    if r["stage"] == "in description":
        return "no distinct measure identified in definition"
    if r["reading"] in ("composite", "behavior", "unrelated scale"):
        return r["reading"]
    if r["stage"] == "nested" and r["row_reading"] == "unrelated scale":
        return "unrelated scale in table"
    if r["stage"] == "other in target" or r["extra"] != "True":
        return "other in target"
    if a["review"]:
        return "earlier review"
    raise ValueError((r["trial"], a["name"], r["idx"]))


def freeze(folder, verify):
    d = setup()[0]
    reviewed = read("review.csv")
    rem = {(v["trial"], v["idx"], v["key"]): v for v in reviewed}
    assert len(rem) == len(reviewed)
    studied = {}
    for r in read("designs.csv.gz"):
        studied.setdefault(r["trial"], []).append(r)
    complete = []
    active = []
    for q in read("screen.csv.gz"):
        n = q["trial"]
        i = q["idx"]
        z = load(folder, n)
        os = outcomes(z)
        x = os[int(i) - 1]
        assert q["sha256"] == sha(x)
        groups = x.get("groups", [])
        for a in studied[n]:
            key = a["key"]
            choice = rem.pop((n, i, key), None)
            if choice:
                assert choice["name"] == a["name"]
            note = choice["assessment"] if choice else default(q, a)
            pos = choice["positions"] if choice else ""
            record = {
                "trial": n,
                "key": key,
                "name": a["name"],
                "idx": i,
                "source": choice["review"] if choice else q["stage"],
                "previous": a["review"],
                "assessment": note,
                "positions": pos,
            }
            complete.append(record)
            if not pos:
                continue
            if q["status"] == "NOT_POSTED":
                raise ValueError(n)
            ps = z["protocolSection"]
            ages = ps["eligibilityModule"].get("stdAges", [])
            prev = set()
            for p in pos.split("+"):
                tr, ct = map(int, p.split("/"))
                assert 0 < tr <= len(groups) and 0 < ct <= len(groups) and tr != ct
                assert (tr, ct) not in prev and (ct, tr) not in prev
                prev.add((tr, ct))
                active.append(
                    {
                        "trial": n,
                        "key": key,
                        "name": a["name"],
                        "idx": i,
                        "role": note,
                        "kind": q["kind"],
                        "extra": q["extra"],
                        "previous": a["same"],
                        "target": a["target"],
                        "condition": "|".join(
                            ps.get("conditionsModule", {}).get("conditions", [])
                        ),
                        "model": a["model"],
                        "ages": "|".join(ages),
                        "treated": tr,
                        "control": ct,
                        "with_label": groups[tr - 1].get("title", ""),
                        "comparison": groups[ct - 1].get("title", ""),
                        "title": q["title"],
                        "unit": q["unit"],
                        "time": q["time"],
                        "digest": q["sha256"],
                    }
                )
    if rem:
        raise ValueError(list(rem)[:4])
    save("decisions.csv.gz", complete, verify)
    save("frozen.csv", active, verify)
    print(
        d,
        len(complete),
        len(active),
        len({r["trial"] for r in active}),
        Counter(r["kind"] for r in active),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    freeze(args.folder, not args.write)

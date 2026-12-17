"""A readable task list for each open drug. Never recode the drug as a failure."""

import argparse

from common import OPEN, emit, read


def make():
    x = read("medicines.csv")
    q = x[x.result.eq(OPEN)].copy()
    out = q[
        [
            "key",
            "name",
            "result",
            "coverage",
            "limit",
            "high_dose",
            "high_total",
            "low_dose",
            "low_total",
            "required",
            "lists",
            "active",
        ]
    ].rename(
        columns={
            "result": "Original result",
            "coverage": "Missing data",
            "limit": "Blood estimate (uM)",
            "high_dose": "Higher level (uM)",
            "high_total": "Plates at higher level",
            "low_dose": "Lower level (uM)",
            "low_total": "Plates at lower level",
            "required": "Readings for complete coverage",
            "lists": "Top tens",
            "active": "Has a separate follow-up plan",
        }
    )

    def reason(r):
        if r.locked:
            return (
                "Repeated miss at "
                + ("higher" if str(r.high_strong) == "True" else "lower")
                + " level"
            )
        if not r.known:
            return (
                "Check chemical identity"
                if r.gap == "material"
                else "Check blood level"
            )
        if r.chosen == 0:
            return "No usable level"
        return "Incomplete"

    out["What we know about the fixed pair"] = [reason(r) for r in q.itertuples()]
    out["Readings to put on hold"] = q.skips
    out["Miss across projects"] = q.projects
    return out.sort_values("name")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    emit("lookup.csv", make(), p.parse_args().check)

"""Keep visit and overall denominators separate. Handle only reviewed label formats."""

import re
from decimal import Decimal

COUNTED = re.compile(r"(?:number of )?(?:participants|patients)", re.IGNORECASE)
PERCENT = re.compile(r"percent[a-z]* of (?:participants|patients)", re.IGNORECASE)
LABELED = {
    "NCT00159861": 2,
    "NCT00323297": 2,
    "NCT00383240": 4,
    "NCT00386100": 2,
    "NCT00406848": 2,
    "NCT00428597": 2,
    "NCT00536471": 4,
    "NCT00737568": 2,
    "NCT00863746": 2,
    "NCT00902174": 2,
    "NCT00918957": 2,
    "NCT00937040": 2,
    "NCT01181895": 3,
    "NCT01564862": 3,
}
# Counts with treatment names or an explicit order in the population description.
EXPLICIT = {"NCT00159861", "NCT00737568", "NCT00902174"}


def embedded(n, label):
    if n == "NCT00918957" and "analyzed" in label:
        match = re.search(r"\((\d+),\s*(\d+)\)", label)
        if not match:
            raise ValueError(label)
        return list(map(int, match.groups()))
    if n == "NCT01181895" and label in (
        "13 hours, 96, 98, 100",
        "23 hours, 94, 101, 99",
    ):
        return list(map(int, label.split(",")[1:]))
    split = re.split(r"\bn\s*=", label, maxsplit=1, flags=re.IGNORECASE)
    if len(split) < 2:
        return []
    if n not in LABELED:
        raise ValueError((n, label))
    nums = list(map(int, re.findall(r"\d+", split[-1])))
    if len(nums) != LABELED[n] or min(nums) < 1:
        raise ValueError((n, label))
    return nums


def denominators(n, a, b):
    # Interpret the counts before selecting the treatment and control groups.
    if a["section_label"] != b["section_label"]:
        raise ValueError(n)
    nums = embedded(n, a["section_label"])
    label = "outcome total only"
    counts = ["", ""]
    if a["section_n"] or b["section_n"]:
        if not (a["section_n"] and b["section_n"]) or nums:
            raise ValueError(n)
        label = "section field"
        counts = [g["section_n"].split()[0] for g in (a, b)]
    elif nums:
        label = (
            "explicit order in text" if n in EXPLICIT else "assumed group order in text"
        )
        counts = [str(nums[int(g["group"][2:])]) for g in (a, b)]
    if any(
        c and int(c) > int(g["outcome_n"].split()[0]) for c, g in zip(counts, (a, b))
    ):
        label = "exceeds outcome total"
        counts = ["", ""]
    return {
        "n_source": label,
        "with_detail_n": counts[0],
        "control_detail_n": counts[1],
    }


def validate_units(a, number):
    if a["statistic"] not in ("NUMBER", "COUNT_OF_PARTICIPANTS"):
        return
    v = Decimal(a["value"])
    if COUNTED.fullmatch(a["units"]):
        maximum = int(number or a["outcome_n"].split()[0])
        if not (0 <= v <= maximum and v == int(v)):
            raise ValueError(a)
    if PERCENT.fullmatch(a["units"]) and not 0 <= v <= 100:
        raise ValueError(a)

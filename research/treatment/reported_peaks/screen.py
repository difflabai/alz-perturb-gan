"""Screen total concentrations for review. No automatic acceptance of inferred group identities."""

import argparse
import re

from thresholds import export, number, read, roster

MEANS = {"MEAN", "GEOMETRIC_MEAN", "MEDIAN"}
UNITS = {
    "pg/ml": 0.001,
    "ng/ml": 1.0,
    "ug/l": 1.0,
    "ug/ml": 1000.0,
    "mg/l": 1000.0,
    "mg/ml": 1e6,
}
MOLAR = {"pm": 1e-6, "nm": 0.001, "um": 1.0, "mmol/l": 1000.0}
FIELDS = ("key", "trial", "outcome")
ITEM = (*FIELDS, "block", "category", "arm")


def idx(r, f=FIELDS):
    return tuple(r[k] for k in f)


def unit_name(s):
    t = s.lower().replace("µ", "u").replace("μ", "u").strip()
    # Keep ambiguous and normalized units out. Do not silently remove a divisor.
    t = t.replace(" per ", "/").replace(" ", "").replace("[", "(").replace("]", ")")
    for word, new in [
        ("milliliters", "ml"),
        ("milliliter", "ml"),
        ("millilitre", "ml"),
        ("mililiter", "ml"),
        ("mililitre", "ml"),
        ("millileter", "ml"),
        ("liters", "l"),
        ("liter", "l"),
        ("litre", "l"),
        ("nano", "n"),
        ("pico", "p"),
        ("micro", "u"),
        ("mikro", "u"),
        ("mcg", "ug"),
        ("grams", "g"),
        ("gram", "g"),
        ("moles", "mol"),
        ("mole", "mol"),
        ("molar", "m"),
    ]:
        t = t.replace(word, new)
    if t in ("(ng/ml)", "(pg/ml)"):
        t = t[1:-1]
    t = re.sub(r"^(n|p|u)g\(\1g\)/ml\(ml\)$", r"\1g/ml", t)
    t = re.sub(r"^([pnu]mol)\(\1\)/l\(l\)$", r"\1/l", t)
    t = re.sub(r"^([pnmu]g/[m]?l|[pnu]mol/l)(?:\(\1\)|\1)$", r"\1", t)
    t = re.sub(r"^([pnu])mol/l$", r"\1m", t)
    if t in ("um(um)", "nm(nm)"):
        t = t[:2]
    t = {"cmaxng/ml": "ng/ml", "ng/ml(90%ci)": "ng/ml"}.get(t, t)
    return t if t in UNITS or t in MOLAR else ""


def convert(x, u, mass):
    if not mass > 0:
        raise ValueError("mass")
    if u in UNITS:
        return x * UNITS[u] / mass
    if u in MOLAR:
        return x * MOLAR[u]
    raise ValueError("unit")


def reported(s):
    # ClinicalTrials.gov displays a comma as a thousands separator.
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", s):
        return None
    return number(s.replace(",", ""))


def classify(a, b, x):
    if x is None:
        return "no screen"
    p = number(b)
    if p is not None and x >= p:
        return "two"
    if x >= float(a):
        return "one"
    return "below"


def screen(r, a):
    age = re.fullmatch(r"(\d+) Years?", r["earliest"])
    n = number(r["block_n"] or r["total_n"])
    u = unit_name(r["unit"])
    v = reported(r["reported"])
    possible = (
        convert(v, u, float(a["mass"])) if u and v is not None and v > 0 else None
    )
    # Labels only help triage. Category-level adjudication comes after checking the record.
    named = lambda s: bool(
        re.search(
            r"(?<![a-z0-9])"
            + re.escape(a["name"].removesuffix(" anhydrous"))
            + r"(?![a-z0-9])",
            s,
            re.IGNORECASE,
        )
    )
    core = " ".join([r["title"], r["period"], r["level"]])
    flags = []
    if not u:
        flags.append("units")
    if v is None or v <= 0:
        flags.append("number")
    if r["summary"] not in MEANS:
        flags.append("statistic")
    if not (age and int(age[1]) >= 18):
        flags.append("age")
    if n is None or n < 2:
        flags.append("size")
    if not named(core):
        flags.append("name")
    if not re.search(r"\b(?:plasma|serum)\b", r["matrix_term"]):
        flags.append("sample")
    if not re.search(r"(?:peak|maxim|c[\s_(]*max|highest)", core, re.IGNORECASE):
        flags.append("peak")
    if a["form"] == "identity":
        flags.append("identity")
    if not flags and r["comment"] == "True":
        flags.append("note")
    lo = (
        possible * float(a["free_low"])
        if possible and float(a["free_low"]) > 0
        else None
    )
    hi = possible * float(a["free_high"]) if possible else None
    return dict(
        **{k: r[k] for k in ITEM},
        name=a["name"],
        unit_code=u,
        screen_total=possible,
        screen_low=lo,
        screen_high=hi,
        at_total=classify(a["first"], a["pair"], possible),
        at_low=classify(a["first"], a["pair"], lo),
        at_high=classify(a["first"], a["pair"], hi),
        flags="|".join(flags),
    )


def compute(write=False):
    targets, l = roster()
    matches = read("outcomes.csv.gz")
    if [idx(x) for x in matches] != [idx(x) for x in l]:
        raise ValueError("terms")
    outcomes = {idx(x): x for x in matches}
    rr = read("groups.csv.gz")
    if len({idx(r, ITEM) for r in rr}) != len(rr):
        raise ValueError("duplicate")
    tests = [screen({**outcomes[idx(r)], **r}, targets[r["key"]]) for r in rr]
    export("screen.csv.gz", tests, write)
    print(
        len(rr),
        "lines",
        sum(r["at_total"] == "two" for r in tests),
        "total fits two",
        sum(r["at_low"] == "two" for r in tests),
        "lower fits two",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    compute(p.parse_args().write)

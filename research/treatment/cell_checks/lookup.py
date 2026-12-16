"""Plain-language readings for the listed medicine lookup."""

import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    with (HERE / path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def match(k):
    return (k["key"], k["panel"], k["dose_uM"])


def rows():
    cells = {match(r): r for r in read("cells.csv")}
    grouped = defaultdict(list)
    for a in read("comparison.csv"):
        c = cells.pop(match(a))
        if any(c[x] != a[x] for x in ("name", "warning", "outcome", "role")):
            raise ValueError("cell record")
        if a["listed"] == "1":
            grouped[a["key"]].append((a, c))
    if cells:
        raise ValueError("incomplete")
    return grouped


def note(a, c):
    p = a["panel"]
    yes = a["outcome"] == "pass"
    caution = a["warning"] == "1"
    if p == "Prestwick":
        sentence = (
            "The airway growth signal rose in both donor samples."
            if yes
            else "The growth signal was low for at least one airway donor."
            if caution
            else "Airway growth missed the target in one or both donors."
        )
        if c["repurchase"] == "1":
            sentence += " Growth rose again with a fresh supply."
        elif c["repurchase"] == "0":
            sentence += " Growth did not rise on retesting."
        if c["sphere_area"] == "1":
            sentence += " Airway cell clusters were larger."
        elif c["sphere_area"] == "0":
            sentence += " The cell clusters did not grow larger."
    elif p == "ENZO":
        sentence = f"At {a['dose_uM']} µM, the airway growth signal was " + (
            "low." if caution else "high." if yes else "below the target."
        )
    elif p == "Epigenetic":
        sentence = (
            "The bone formation marker and both cell activity readings met the targets."
            if yes
            else "Cell activity was low in the bone formation test."
        )
        if not c["alp"]:
            sentence += " The formation reading was missing."
    elif p == "Signaling":
        sentence = (
            "The bone formation marker was "
            + ("low." if caution else "above the warning level.")
            + " This study lacked a separate cell health check."
        )
    elif p == "Tau":
        sentence = (
            "The tau marker fell and cell energy met the target twice."
            if yes
            else "Cell energy was low in at least one tau test."
            if caution
            else "The tau marker missed the target on at least one reading."
        )
    elif p == "Amyloid":
        sentence = (
            "The amyloid and cell count checks passed."
            if yes
            else "The cell count was low in the amyloid test."
            if caution
            else "The amyloid test missed its target."
        )
        if yes and not int(c["retests"]):
            sentence += " We lack a repeat at the lower level."
    elif p == "Glia":
        sentence = (
            "Nerve and support cell counts met the targets in two later rat cell runs."
            if yes
            else "The nerve cell test passed. Adding support cells changed the result."
            if caution
            else "The rat cell counts missed the joint target."
        )
    else:
        raise ValueError(p)
    return sentence


def status(a):
    if not a["dose_uM"]:
        return "We couldn’t verify the drug level."
    if a["within_low"] == "1":
        return "The lab level fit the blood estimate."
    if a["within_high"] == "1":
        return "It fit only the higher blood estimate."
    if a["within_high"] == "0" or a["above_ceiling"] == "1":
        return "The lab level was above the blood estimate."
    if a["name"] in {"leflunomide", "nabumetone"}:
        return "The main form in blood after oral use differs from the form tested."
    return "We cannot verify this level in blood."


def make(check):
    lookup = []
    for k, v in sorted(rows().items()):
        first = v[0][0]
        if len({r["lab_decision"] for r, c in v}) != 1:
            raise ValueError(k)
        if len(v) == 2 and all(r["panel"] == "ENZO" for r, c in v):
            phrases = [note(r, c) for r, c in v]
            if len({status(r) for r, c in v}) == 1 and "fit" not in status(first):
                phrases.append(
                    "Neither level fit the blood estimate."
                    if first["within_high"] == "0"
                    else "We cannot verify either level in blood."
                )
            else:
                phrases = [note(r, c) + " " + status(r) for r, c in v]
        else:
            phrases = []
            for r, c in v:
                sentence = note(r, c)
                if r["outcome"] == "pass" or r["warning"] == "1" or len(v) == 1:
                    sentence += " " + status(r)
                phrases.append(sentence)

        def yes(f, entries=v):
            return int(any(f(r) for r, c in entries))

        lookup.append(
            {
                "key": k,
                "name": first["name"],
                "original": first["lab_decision"],
                "gap": int(first["lab_decision"] == "Too little data"),
                "panels": "|".join(dict.fromkeys(r["panel"] for r, c in v)),
                "in_range": yes(lambda r: r["within_low"] == "1"),
                "signal": yes(lambda r: r["outcome"] == "pass"),
                "signal_in_range": yes(
                    lambda r: r["outcome"] == "pass" and r["within_low"] == "1"
                ),
                "warning": yes(lambda r: r["warning"] == "1"),
                "warning_in_range": yes(
                    lambda r: r["warning"] == "1" and r["within_low"] == "1"
                ),
                "note": " ".join(phrases),
            }
        )
    import io

    s = io.StringIO()
    dest = HERE / "lookup.csv"
    writer = csv.DictWriter(s, fieldnames=list(lookup[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(lookup)
    if check:
        if dest.read_bytes() != s.getvalue().encode():
            raise ValueError(dest)
    else:
        dest.write_bytes(s.getvalue().encode())
    print(
        "listed",
        len(lookup),
        "open",
        sum(r["gap"] for r in lookup),
        "in range",
        sum(r["in_range"] for r in lookup),
        "signals",
        sum(r["signal"] for r in lookup),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    make(not p.parse_args().write)

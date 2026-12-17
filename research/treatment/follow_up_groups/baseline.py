"""Round-one medicine groups. Keep the public survey files outside the repo."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "daily_function"))
import files
from cohorts import rosters, safe
from files import GROUPS, KEY, STUDY, inputs, verify

EXTRA = HERE / "condition_sources.csv"
if STUDY == "copd":
    for r in csv.DictReader(EXTRA.read_text().splitlines()):
        if r["role"] != "condition":
            raise ValueError("Only condition files needed")
        files.MAPPING["condition", int(r["year"])] = r


def save(frame, name, write):
    raw = frame.to_csv(index=False, lineterminator="\n", float_format="%.8g").encode()
    p = HERE / (name + ".csv")
    if write:
        p.write_bytes(raw)
    elif not p.exists() or raw != p.read_bytes():
        raise ValueError(f"Changed {name}")


def args():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--download", action="store_true")
    return p.parse_args()


TARGETS = {
    "copd": [
        (
            "losartan",
            "arb",
            [
                "valsartan",
                "irbesartan",
                "telmisartan",
                "candesartan",
                "eprosartan",
                "olmesartan",
                "azilsartan",
            ],
        )
    ],
    "osteo": [("atenolol", "beta", ["metoprolol", "bisoprolol", "nebivolol"])],
    "alz": [
        ("trazodone", "night", ["mirtazapine", "zolpidem", "eszopiclone"]),
        ("celecoxib", "nsaid", ["ibuprofen", "naproxen", "meloxicam"]),
    ],
}
WIDER = {
    "losartan": [("ace", "lisinopril"), ("calcium", "amlodipine")],
    "trazodone": [("ssri", "sertraline")],
}


def groups():
    g = GROUPS.copy()
    for code, add in [
        ("arb", ["candesartan", "eprosartan", "olmesartan", "azilsartan"]),
        ("beta", ["bisoprolol", "nebivolol"]),
    ]:
        flag = g.group.eq(code)
        x = g.loc[flag, "extra_exclusions"].item().split()
        if not set(add) <= set(x):
            raise ValueError(code)
        g.loc[flag, "others"] += " " + " ".join(add)
        g.loc[flag, "extra_exclusions"] = " ".join(z for z in x if z not in add)
    if STUDY == "alz":
        g.loc[len(g)] = [
            "night",
            "trazodone",
            "mirtazapine zolpidem eszopiclone",
            "zaleplon",
            "all",
        ]
    return g


def eligible(v):
    if STUDY == "copd":
        return v.EMPHDXY1.eq(1) | v.CHBRON1.eq(1)
    if STUDY == "osteo":
        return v.fracture.eq(0)
    return v.COGLIM1.eq(2)


def population(ids, rx):
    repeat = (
        rx.loc[rx.PURCHRD.eq(2), KEY + ["drug"]].drop_duplicates().assign(repeat2=True)
    )
    sets = {}
    for grp, v in rosters(ids, rx, groups()):
        v = v.merge(repeat, on=KEY + ["drug"], how="left", validate="1:1")
        v["repeat2"] = v.repeat2.eq(True)
        sets[grp.group] = v
    return sets


def recode(v, first, alts, remove):
    x = (
        v.loc[v.drug.isin([first, *alts])]
        .drop(columns=["uses_" + s for s in remove])
        .copy()
    )
    x["first"] = x.drug.eq(first).astype(int)
    if x.duplicated(KEY).any():
        raise ValueError("Person counted twice")
    return x


def assemble(people, rx):
    by_group = population(people, rx)
    roster = []
    samples = {}

    def add(t, code, alts, v, remove, kind, label):
        x = recode(v, t, alts, remove)
        chosen = x.loc[eligible(x)]
        n = [int(chosen["first"].eq(i).sum()) for i in [1, 0]]
        row = {
            "first": t,
            "second": label,
            "kind": kind,
            "medicines": "|".join(alts),
            "first_start": safe(n[0]),
            "second_start": safe(n[1]),
            "ready": int(min(n) >= 100),
        }
        samples[t, label] = (row, x)
        roster.append(row)
        return n[1]

    for t, code, alts in TARGETS[STUDY]:
        v = by_group[code]
        add(t, code, alts, v, [code], "group", "group")
        Ns = []
        for a in alts:
            Ns.append(add(t, code, [a], v, [code], "single", a))
        largest = alts[np.argmax(Ns)]
        samples[t, largest][0]["kind"] = "largest"
        for code2, a in WIDER.get(t, []):
            # Remove overlap before joining distinct families. Do not balance on
            # variables that are just alternative names for treatment assignment.
            z = by_group[code2]
            pair = pd.concat(
                [
                    v[v["uses_" + code2].eq(0) & v.drug.eq(t)],
                    z[z["uses_" + code].eq(0) & z.drug.eq(a)],
                ],
                ignore_index=True,
            )
            add(t, code, [a], pair, [code, code2], "wider", a)
    return pd.DataFrame(roster), samples


if __name__ == "__main__":
    a = args()
    verify(a.cache, a.download)
    people, rx, clusters = inputs(a.cache, False)
    rows, _ = assemble(people, rx)
    save(rows, "groups", a.write)
    print(
        STUDY,
        rows[
            ["first", "second", "kind", "first_start", "second_start", "ready"]
        ].to_string(index=False),
    )

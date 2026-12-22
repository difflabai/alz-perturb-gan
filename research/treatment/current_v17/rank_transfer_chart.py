"""Display exactly which signals a drug-selection method found at its budget."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, TEAL, Canvas

ROOT = Path(__file__).resolve().parent / "rank_transfer"
DISEASE = "alz"
SIZE = {"copd": (25, 4), "osteo": (4, 2), "alz": (39, 4)}[DISEASE]
TITLE = "Which drugs made the cut?"
SUBTITLE = {
    "copd": "4 places for 25 drugs",
    "osteo": "2 places for 4 drugs",
    "alz": "4 places for 39 drugs",
}[DISEASE]
COLUMNS = ("Drug", "Start", "Search", "Trial")
DISPLAY = {
    "copd": [
        "umeclidinium",
        "tadalafil",
        "revefenacin",
        "aclidinium",
        "tiotropium",
        "formoterol",
    ],
    "osteo": ["odanacatib", "risedronate", "zoledronic_acid", "phylloquinone"],
    "alz": [
        "galantamine",
        "raloxifene",
        "valproic_acid",
        "elenbecestat",
        "semagacestat",
        "resveratrol",
    ],
}[DISEASE]
LABELS = {
    "valproic_acid": "Valproate",
    "phylloquinone": "Vitamin K1",
    "zoledronic_acid": "Zoledronic acid",
}
VERSION = "precision" if DISEASE == "alz" else "release"
HEIGHT = 217 + 77 * len(DISPLAY)


def read(file):
    with (ROOT / file).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def extract():
    import hashlib
    import json

    for source, file in [
        ("frozen.json", "predictions.csv"),
        ("audit.json", "trials.csv"),
    ]:
        record = json.loads((ROOT / source).read_bytes())
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != (
            record["outputs"]["trials"]
            if source == "audit.json"
            else record["lists"][file]
        ):
            raise ValueError("Changed chart input")
    p = read("predictions.csv")
    g = {r["name"]: r for r in read("trials.csv") if r["sequence"] == "1"}
    if len(g) != SIZE[0]:
        raise ValueError("Roster changed")
    by = {}
    for method in ("starter", VERSION):
        matching = [
            r
            for r in p
            if r["scope"] == "both"
            and r["method"] == method
            and (
                (r["run"], r["step"])
                == (("", "") if method == "starter" else ("both", "1200"))
            )
        ]
        group = {r["name"]: r for r in matching}
        if (
            len(matching) != SIZE[0]
            or set(group) != set(g)
            or sorted(int(r["rank"]) for r in matching) != list(range(1, SIZE[0] + 1))
        ):
            raise ValueError("Incomplete two-seed comparison")
        if any(
            (int(r["rank"]) <= SIZE[1]) != (r["picked"] == "True") for r in matching
        ):
            raise ValueError("Check the cutoff")
        by[method] = group
    if {k for k, r in g.items() if r["updated"] == "pass"} - set(DISPLAY):
        raise ValueError("Show every signal")
    if {k for k, r in by[VERSION].items() if r["picked"] == "True"} != set(
        DISPLAY[: SIZE[1]]
    ):
        raise ValueError("Show every selected drug first")
    data = []
    for k in DISPLAY:
        a, b = by["starter"][k], by[VERSION][k]
        t = g[k]
        if t["trial"] != a["trial"] or t["trial"] != b["trial"]:
            raise ValueError("Changed trial")
        tag = {"unknown": "Unclear", "pass": "Signal", "fail": "Miss"}[t["updated"]]
        reason = {
            "odanacatib": "Strokes",
            "semagacestat": "More exits",
            "raloxifene": "See harm",
            "resveratrol": "See harm",
            "tadalafil": "See deaths",
            "elenbecestat": "More exits",
        }.get(k)
        if bool(reason) != (t["any_flag"] == "True"):
            raise ValueError("Check warnings")
        if k == "valproic_acid":
            reason = "More stops"
        if reason:
            tag += " · " + reason
        data.append((LABELS.get(k, k.capitalize()), a["rank"], b["rank"], tag))
    return data


def table():
    def word(k):
        return k + (" · picked" if int(k) <= SIZE[1] else " · out")

    # Keep the table explicit when the full chart is unavailable.
    warnings = {
        "See deaths": "deaths include people never dosed",
        "See harm": "more serious events",
        "More stops": "more discontinuations after adverse events",
        "More exits": "more trial exits after adverse events",
        "Strokes": "more strokes",
    }
    result = []
    for name, a, b, trial in extract():
        label, _, warning = trial.partition(" · ")
        result.append(
            (
                name,
                word(a),
                word(b),
                label + (" · " + warnings[warning] if warning else ""),
            )
        )
    return result


def render():
    rows = table()
    explain = "Start and Search show rank. Highlighted ranks made the cut. Signal means one favorable trial result. Warnings are reasons to check harms. "
    c = Canvas(
        HEIGHT,
        TITLE,
        explain
        + " ".join(
            f"{name}, start {start}, search {search}, {trial}."
            for name, start, search, trial in rows
        ),
    )
    c.text(21, 36, TITLE, 26, 700)
    c.text(21, 68, SUBTITLE + " · Rank 1 comes first", 20, 400, GRAY)
    for x, w in [(21, "Drug"), (239, "Start"), (342, "Search"), (460, "Trial")]:
        c.text(x, 114, w, 20, 700, GRAY, center=x != 21)
    c.rule(130)
    for j, (name, before, after, flag) in enumerate(extract()):
        y = 130 + 77 * j
        c.text(21, y + 45, name, 21 if len(name) < 14 else 19, 700, INK)
        for x, rank in [(239, before), (342, after)]:
            picked = int(rank) <= SIZE[1]
            if picked:
                c.parts.append(
                    f'<rect x="{x - 44}" y="{y + 12}" width="88" height="53" rx="10" fill="{TEAL}"/>'
                )
            c.text(x, y + 35, rank, 21, 700, "#ffffff" if picked else INK, center=True)
            c.text(
                x,
                y + 56,
                "Picked" if picked else "Out",
                17,
                600,
                "#ffffff" if picked else GRAY,
                center=True,
            )
        outcome, _, note = flag.partition(" · ")
        color = TEAL if outcome == "Signal" else GRAY
        c.text(460, y + (35 if note else 46), outcome, 20, 700, color, center=True)
        if note:
            c.text(460, y + 57, note, 17, 700, OCHRE, center=True)
        c.rule(y + 77)
    c.text(21, HEIGHT - 50, "Signal means one favorable trial result.", 19, 500, INK)
    c.text(
        21,
        HEIGHT - 22,
        {
            "alz": "Search required a proposed software fix.",
            "copd": "Three deaths occurred before any tadalafil.",
            "osteo": "Odanacatib had fewer fractures, more strokes.",
        }[DISEASE],
        19,
        400,
        GRAY,
    )
    return c.finish()

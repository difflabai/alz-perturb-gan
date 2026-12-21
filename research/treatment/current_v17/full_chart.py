"""Compare the same drugs using a short prefix and an extended CellGemma generation."""

import csv
import gzip
import json
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, TEAL, Canvas

HERE = Path(__file__).resolve().parent
P = HERE / "full_decoder"
VIEW = [
    "balanced_generated",
    "short_generated",
    "decoded_generated",
    "decoded_direct",
    "enrolled",
]
DISPLAY = ["Early read", "Short list", "Long list", "Measured tissue", "Trial size"]
OUTCOME = {
    "pass": ("Signal", TEAL),
    "fail": ("Miss", OCHRE),
    "unknown": ("Unclear", GRAY),
}
LABELS = {
    "docosahexaenoic_acid": "DHA (omega-3)",
    "AZD7624": "AZD7624",
    "phylloquinone": "Vitamin K1",
    "zoledronic_acid": "Zoledronic acid",
}


def rows():
    with gzip.open(P / "graded.csv.gz", "rt", encoding="utf-8") as file:
        trial = [
            r
            for r in csv.DictReader(file)
            if r["panel"] == "daily" and r["method"] in VIEW
        ]
    grouped = {
        method: {x["parent"]: x for x in trial if x["method"] == method}
        for method in VIEW
    }
    a = grouped[VIEW[2]]
    if (
        not a
        or len(trial) != len(VIEW) * len(a)
        or any(set(v) != set(a) for v in grouped.values())
    ):
        raise ValueError("Missing comparisons")
    k = sum(t["picked"] == "True" for t in a.values())
    if not 1 <= k <= 4:
        raise ValueError("Unexpected shortlist")
    chosen = {
        i
        for i in a
        if a[i]["outcome"] == "pass"
        or any(g[i]["picked"] == "True" for g in grouped.values())
    }
    info = []
    for key in sorted(chosen, key=lambda k: int(a[k]["rank"])):
        name = a[key]["drug"]
        point = a[key]
        label = LABELS.get(name, name.replace("_", " ").capitalize())
        ranks = []
        for method in VIEW:
            row = grouped[method][key]
            place = int(row["rank"])
            if (place <= k) != (row["picked"] == "True") or (
                row["outcome"],
                row["trial"],
            ) != (point["outcome"], point["trial"]):
                raise ValueError("Mixed outcomes or ranks")
            ranks.append(place)
        info.append((label, ranks, point["outcome"]))
    count = json.loads((P / "decision.json").read_bytes())
    if sum(row[2] == "pass" for row in info[:k]) != count["hits"]:
        raise ValueError("Different result")
    return len(a), k, info


def render():
    n, k, items = rows()
    title = "Did longer answers improve our picks?"
    desc = (
        f"Ranks among {n} drugs for every pick by any of five methods and every signal. "
        + " ".join(
            f"{name}. "
            + ", ".join(
                f"{label} {rank}" for label, rank in zip(DISPLAY, ranks, strict=True)
            )
            + f". {OUTCOME[status][0]}."
            for name, ranks, status in items
        )
    )
    end = 153 + len(items) * 46
    c = Canvas(end + 160, title, desc)
    c.text(20, 35, title, 24, 700)
    c.text(
        20,
        65,
        f"{k} picks per list from {n} drugs. The filled ranks made the cut.",
        18,
        400,
        GRAY,
    )
    for x, first, second in [
        (215, "Early", "read"),
        (274, "Short", "list"),
        (330, "Long", "list"),
        (392, "Tissue", "data"),
        (448, "Trial", "size"),
        (501, "Trial", "result"),
    ]:
        c.text(x, 104, first, 16, 700, INK, True)
        c.text(x, 124, second, 16, 700, INK, True)
    c.text(20, 123, "Drug", 18, 700)
    c.rule(139)
    for j, (name, ranks, verdict) in enumerate(items):
        y = 163 + 46 * j
        c.text(18, y + 6, name, 17 if len(name) < 19 else 15, 600 if j < k else 400)
        for x, pos in zip([215, 274, 330, 392, 448], ranks, strict=True):
            if pos <= k:
                c.parts.append(
                    f'<rect x="{x - 19}" y="{y - 16}" width="38" height="32" rx="7" fill="{TEAL if x == 330 else INK}"/>'
                )
            c.text(
                x,
                y + 6,
                pos,
                18,
                700 if pos <= k else 400,
                "#fff" if pos <= k else GRAY,
                True,
            )
        label, ink = OUTCOME[verdict]
        c.text(501, y + 6, label, 16, 700, ink, True)
        if j == k - 1:
            c.rule(y + 22)
    c.rule(end - 5)
    c.text(20, end + 24, "The first three rankings use ParticleGAN.", 18, 500)
    c.text(
        20,
        end + 48,
        "Early uses only the first two predicted positions.",
        18,
        400,
        GRAY,
    )
    c.text(20, end + 72, "Short and long read the same CellGemma answer", 18, 400, GRAY)
    c.text(
        20,
        end + 95,
        "up to 1,024 and 8,192 tokens. Tissue data uses the",
        18,
        400,
        GRAY,
    )
    c.text(
        20, end + 118, "long version with measured tissue. Each trial", 18, 400, GRAY
    )
    c.text(
        20, end + 141, "result applies only to the outcome we checked.", 18, 400, GRAY
    )
    return c.finish()


def headline_rows():
    n, k, r = rows()
    if (n, k) != (39, 4) or [(name, grade) for name, _, grade in r[:4]] != [
        ("Resveratrol", "pass"),
        ("Semagacestat", "fail"),
        ("Lanabecestat", "fail"),
        ("Galantamine", "pass"),
    ]:
        raise ValueError("Different daily outcomes")
    interpretation = [
        "Less decline",
        "Harm at higher dose",
        "No clear benefit",
        "Less decline",
    ]
    return [
        (name, ranks[2], ranks[3], interpretation[i])
        for i, (name, ranks, _) in enumerate(r[:k])
    ]


def headline():
    data = headline_rows()
    desc = (
        "Our ranking and the same method using measured brain tissue. Four places among 39 medicines. "
        + " ".join(
            f"{name} ranked {a} versus {b}. {trial}." for name, a, b, trial in data
        )
    )
    c = Canvas(470, "What happened in daily life?", desc)
    c.text(20, 34, "Alzheimer’s   /   4 picks from 39 medicines", 20, 700, TEAL)
    c.text(20, 80, "What happened in daily life?", 28, 700)
    c.text(20, 115, "Rank using ParticleGAN or measured tissue", 21, 400, GRAY)
    for x, label in [
        (20, "Medicine"),
        (193, "Model"),
        (269, "Tissue"),
        (353, "Trial result"),
    ]:
        c.text(x, 158, label, 18, 700, INK)
    c.rule(173)
    for i, (name, a, b, result) in enumerate(data):
        y = 206 + i * 56
        c.text(20, y + 5, name, 20, 600)
        for x, j in [(218, a), (294, b)]:
            if j <= 4:
                c.parts.append(
                    f'<rect x="{x - 18}" y="{y - 19}" width="36" height="36" rx="7" fill="{INK}"/>'
                )
            c.text(x, y + 6, j, 21, 700, "#fff" if j <= 4 else INK, True)
        ink = TEAL if result == "Less decline" else OCHRE if i == 1 else GRAY
        if i == 1:
            c.text(351, y - 6, "Harm at the", 18, 700, ink)
            c.text(351, y + 15, "higher dose", 18, 700, ink)
        else:
            c.text(351, y + 6, result, 18, 700, ink)
    c.rule(401)
    c.text(20, 430, "The first four ranks made each list.", 19, 400, GRAY)
    c.text(20, 456, "Both signals came from secondary measures.", 19, 400, GRAY)
    return c.finish()

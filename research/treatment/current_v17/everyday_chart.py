"""Small molecule picks and the result of the locked trial comparison, drawn directly from the data."""

import argparse
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "everyday"
DEST = HERE.parents[2] / "docs/everyday.svg"
NAMES = {"phylloquinone": "Vitamin K1", "zoledronic_acid": "Zoledronic acid"}
PG = "gene_generated"
CONTROL = "gene_direct"
CONTEXT = {
    "revefenacin": (
        "Breathing and daily life",
        "The breathing score was a secondary measure.",
        "Neither trial cleared its multiple-test correction.",
    ),
    "odanacatib": (
        "Fewer fractures",
        "Odanacatib reduced fractures but raised stroke risk.",
        "The developers stopped work on it.",
    ),
    "galantamine": (
        "Everyday activities",
        "The difference with galantamine was small.",
        "A second trial left room for no difference.",
    ),
}
RESULTS = {
    "pass": ("Signal", "#155e55", "#d9f3ea"),
    "fail": ("Unclear", "#354969", "#e8eff8"),
    "unknown": ("Missing test", "#78440e", "#fef0cf"),
}


def read(name):
    with (BASE / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def rows():
    r = read("ranks")
    outcome = {v["trial"]: v for v in read("results") if v["selected"] == "True"}
    selected = {}
    for method in (PG, CONTROL, "enrolled"):
        pick = {
            v["trial"]: int(v["rank"])
            for v in r
            if v["panel"] == "structure"
            and v["method"] == method
            and v["picked"] == "True"
        }
        if sorted(pick.values()) != list(range(1, len(pick) + 1)):
            raise ValueError("Dropped rank")
        key = next(
            v
            for v in read("comparison")
            if v["panel"] == "structure"
            and v["method"] == method
            and v["subset"] == "all"
        )
        if [outcome[i]["drug"] for i in pick] != key["picks"].split("|") or sum(
            outcome[i]["outcome"] == "pass" for i in pick
        ) != int(key["hits"]):
            raise ValueError("Changed picks")
        selected[method] = pick
    a, b = selected[PG], selected[CONTROL]
    (winner,) = [i for i in a if outcome[i]["outcome"] == "pass"]
    if (
        winner not in b
        or len(a) != len(b)
        or sum(outcome[i]["outcome"] == "pass" for i in b) != 1
    ):
        raise ValueError("Review comparison")
    context = CONTEXT[outcome[winner]["drug"]]
    c = selected["enrolled"] if outcome[winner]["drug"] == "odanacatib" else {}
    data = []
    for i in dict.fromkeys([winner, *a, *b, *c]):
        o = outcome[i]
        data.append(
            (
                NAMES.get(o["drug"], o["drug"].capitalize()),
                a.get(i),
                b.get(i),
                o["outcome"],
            )
        )
    return context, data, len(a)


def render():
    (question, caution, why), data, k = rows()
    dark = "#112e42"
    soft = "#435d6d"
    title = "Both lists found the same signal"
    subtitle = f"{question} · {k} picks per list"
    desc = " ".join(
        f"{label}. ParticleGAN {a or 'outside list'}. Measured {b or 'outside list'}. {RESULTS[result][0]}."
        for label, a, b, result in data
    )
    bottom = 187 + len(data) * 51
    height = bottom + 176
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 {height}" width="540" height="{height}" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}. {subtitle}.</title>',
        f'<desc id="d">{escape(desc)} {escape(caution + " " + why)}</desc>',
        f'<rect width="540" height="{height}" rx="18" fill="#f7fafb"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, t, size=17, weight=400, color=dark, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(str(t))}</text>'
        )

    label(22, 34, subtitle, 17, 600, "#116761")
    label(22, 71, title, 28, 700)
    label(22, 103, "CellGemma ranked drugs using two tissue profiles.", 18)
    label(22, 128, "Numbers show rank. A dash means outside the list.", 17, 400, soft)
    for x, t in [
        (22, "Drug"),
        (228, "ParticleGAN"),
        (337, "Measured"),
        (460, "Trial result"),
    ]:
        label(x, 164, t, 16, 700, soft, "start" if x == 22 else "middle")
    for j, (name, a, b, result) in enumerate(data):
        y = 181 + j * 51
        svg.append(f'<path d="M22 {y}H518" stroke="#cddbe1"/>')
        label(22, y + 31, name, 17, 600)
        for x, val in [(228, a), (337, b)]:
            label(x, y + 32, val or "–", 20, 700, dark if val else soft, "middle")
        word, fg, bg = RESULTS[result]
        svg.append(
            f'<rect x="401" y="{y + 8}" width="118" height="34" rx="8" fill="{bg}"/>'
        )
        label(460, y + 31, word, 16, 700, fg, "middle")
    label(22, bottom + 24, caution, 17, 700)
    label(22, bottom + 49, why, 17, 700)
    label(
        22,
        bottom + 88,
        "Signal means a possible benefit on our chosen test.",
        17,
        400,
        soft,
    )
    label(
        22,
        bottom + 113,
        "Unclear means it didn’t pass. Missing test means",
        17,
        400,
        soft,
    )
    label(22, bottom + 138, "we couldn’t score the comparison.", 17, 400, soft)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    if p.parse_args().check:
        if render() != DEST.read_text():
            raise SystemExit("Stale chart")
    else:
        DEST.write_text(render())

"""Render the donor summaries from the checked measurement files, without JS."""

import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def one(values):
    (v,) = values
    return v


def data():
    primary = [
        r
        for r in rows("levels.csv")
        if r["primary"] == "True" and r["enough"] == "True"
    ]
    scope = one({r["panel"] for r in primary})
    if scope == "A549":
        items = []
        for drug in [
            "vorinostat",
            "nadolol",
            "lansoprazole",
            "quetiapine",
            "primidone",
        ]:
            f = one(r for r in primary if r["name"] == drug)
            if float(f["level"]) != float(f["old_level"]):
                raise ValueError("dose")
            items.append(
                (
                    drug.capitalize(),
                    int(f["above"]),
                    int(f["old_hit"] == "True"),
                    f["level"],
                )
            )
        return scope, items
    if scope == "neural":
        items = []
        for drug in ["trazodone", "vorinostat"]:
            f = one(r for r in primary if r["name"] == drug and r["level"] == "1")
            items.append(
                (drug.capitalize(), int(f["above"]), int(f["units"]), "Early cells")
            )
        n = [r for r in rows("neuron_pairs.csv") if r["level"] == "1"]
        items.append(
            ("Vorinostat", sum(r["above"] == "True" for r in n), len(n), "Neurons")
        )
        return scope, items
    if scope != "myeloid":
        raise ValueError("unexpected group")
    items = []
    for drug in ["Azacitidine", "Colchicine", "Midostaurin", "Pitavastatin Calcium"]:
        f = one(
            r
            for r in rows("other_summary.csv")
            if r["drug"] == drug and r["panel"] == "myeloid"
        )
        if drug == "Pitavastatin Calcium":
            ratio = 1 / max(float(r["free_uM"]) for r in rows("pitavastatin.csv"))
            text = f"over {int(ratio // 10) * 10}×"
        else:
            g = one(r for r in primary if r["drug"] == drug)
            if g["level"] != "1" or g["above"] != f["passed"]:
                raise ValueError(drug)
            ratio = 1 / float(g["free_peak_max_uM"])
            text = "varies" if ratio < 1 else f"over {int(ratio)}×"
        items.append((drug.split()[0], int(f["passed"]), int(f["donors"]), text))
    return scope, items


def chart():
    scope, items = data()
    lung = scope == "A549"
    bone = scope == "myeloid"
    heading = {
        "A549": "No drug cleared both times",
        "myeloid": "Which donors cleared the target?",
        "neural": "Did the gene change repeat?",
    }[scope]
    note = {
        "A549": "Same drug level in two labs • one cell line",
        "myeloid": "Four examples at one lab level (1 µM)",
        "neural": "Same level (1 µM) in two experiments",
    }[scope]
    footer = {
        "A549": "None of 21 nearby comparisons passed both.",
        "myeloid": "High levels limit what these results tell us.",
        "neural": "The 8 neuron pairs came from just 2 lines.",
    }[scope]
    h = 174 + len(items) * 52
    ink = "#162d46"
    sub = "#3b5571"
    sky = "#e5edf4"
    blue = "#155781"
    white = "#ffffff"
    alt = []
    buf = [f'<rect width="540" height="{h}" rx="14" fill="#f3f7fb"/>']

    def text(x, y, s, fs=20, bold=False, anchor="start", color=ink):
        buf.append(
            f'<text x="{x}" y="{y}" font-size="{fs}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    text(22, 37, heading, 26, True)
    text(22, 68, note, 20, color=sub)
    columns = (
        ["Medicine", "Lab µM", "6 h", "24 h"]
        if lung
        else (
            ["Medicine", "Donors", "Above blood*"]
            if bone
            else ["Medicine", "Cells", "Cleared target"]
        )
    )
    x = [22, 242, 354, 462] if lung else [22, 247, 436]
    for j, label in enumerate(columns):
        text(x[j], 109, label, 19, True, "middle" if j else "start", sub)
    for i, (drug, n, m, context) in enumerate(items):
        y = 145 + 52 * i
        buf.append(f'<path d="M22 {y - 23}H518" stroke="#c9d7e3"/>')
        text(22, y + 8, drug, 21, True)
        if lung:
            text(242, y + 8, context, 21, False, "middle")
            for center, v in [(354, n), (462, m)]:
                buf.append(
                    f'<rect x="{center - 42}" y="{y - 16}" width="84" height="36" rx="7" fill="{blue if v else sky}"/>'
                )
                text(
                    center,
                    y + 9,
                    "Yes" if v else "No",
                    20,
                    True,
                    "middle",
                    white if v else ink,
                )
            alt.append(
                f"{drug} at {context} micromolar, {'yes' if n else 'no'} at six hours and {'yes' if m else 'no'} at 24 hours."
            )
        else:
            if bone:
                for k in range(m):
                    cx = 205 + k * 26
                    buf.append(
                        f'<circle cx="{cx}" cy="{y + 1}" r="10" stroke="{blue}" stroke-width="2" fill="{blue if k < n else white}"/>'
                    )
                text(308, y + 8, f"{n}/{m}", 20, True, "middle")
                text(436, y + 8, context, 21, True, "middle", sub)
            else:
                text(247, y + 8, context, 20, False, "middle")
                width = 10
                for k in range(m):
                    buf.append(
                        f'<rect x="{352 + 10 * k}" y="{y - 9}" width="{width - 3}" height="23" rx="2" fill="{blue if k < n else "#c1d0de"}"/>'
                    )
                text(518, y + 8, f"{n}/{m}", 19, True, "end")
            alt.append(
                f"{drug}, {n} of {m} cleared the target. "
                + (
                    "Lab level relative to estimated free blood peak " + context + "."
                    if bone
                    else context + "."
                )
            )
    text(22, h - 19, footer, 20, True, color=sub)
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 {h}" role="img" aria-labelledby="title detail" font-family="Arial, sans-serif">',
            f'<title id="title">{escape(heading)}</title>',
            f'<desc id="detail">{escape(" ".join(alt))}</desc>',
            *buf,
            "</svg>",
            "",
        ]
    )


if __name__ == "__main__":
    print(chart(), end="")

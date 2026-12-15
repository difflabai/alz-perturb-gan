"""Rat culture repeats and paired scores from a separate patch study."""

from collections import defaultdict

from charts import BLUE, MUTED, PALE, Chart, bars, box, read, text


def people():
    source = "rivastigmine/outcomes.csv"
    (row,) = [r for r in read(source) if r["group"] == "all"]
    labels = [
        ("only_cog", "Daily skills only"),
        ("only_adl", "Thinking only"),
        ("both", "Neither score"),
        ("neither", "Both scores"),
    ]
    values = [
        (name, int(row[key]), row[key], key.startswith("only")) for key, name in labels
    ]
    if sum(value for _, value, _, _ in values) != int(row["released"]):
        raise ValueError("Missing paired score")
    return bars(
        "Which scores declined?",
        f"{row['released']} people using rivastigmine patches",
        source,
        ("Decline", "People"),
        values,
        maximum=90,
        label_width=162,
        footnote="Everyone used a patch. There was no untreated group.",
    )


def candidates():
    source = "glia/replicates.csv"
    repeats = defaultdict(dict)
    for row in read(source):
        run = int(row["repeat"])
        if run in repeats[row["code"]]:
            raise ValueError("Duplicate compound and repeat")
        repeats[row["code"]][run] = row["passes"] == "True"
    screen = read("glia/confirmation.csv")
    confirmed = [r for r in screen if r["confirmed"] == "True"]
    if not confirmed or {r["code"] for r in confirmed} != {
        code for code, runs in repeats.items() if sum(runs.values()) >= 2
    }:
        raise ValueError("Include every compound passing at least two repeats")
    confirmed.sort(key=lambda r: -int(r["n_pass"]))
    labels = {
        "CHEMBL1914489": "AZD1981",
        "CHEMBL119385": "Neflamapimod",
        "CHEMBL3634312": "CHEMBL3634312",
        "CHEMBL717": "Medroxyprogesterone\nacetate",
    }
    marks = [text(24, 107, "Compound", size=17, weight=600, fill=MUTED)]
    for x, label in zip((291, 365, 439, 500), ("Run 2", "Run 3", "Run 4", "Total")):
        marks.append(
            text(x, 107, label, size=17, weight=600, fill=MUTED, anchor="middle")
        )
    rows = []
    for i, row in enumerate(confirmed):
        code = row["code"]
        passed = [repeats[code][j] for j in (2, 3, 4)]
        if sum(passed) != int(row["n_pass"]):
            raise ValueError(f"Repeat count disagrees for {code}")
        label = labels.get(code, row["drug"])
        lines = label.split("\n")
        y = 137 + i * 37
        for j, line in enumerate(lines):
            marks.append(
                text(
                    24,
                    y + 6 + j * 19,
                    line,
                    size=18,
                    weight=700 if all(passed) else 400,
                )
            )
        for x, ok in zip((291, 365, 439), passed):
            if ok:
                marks.append(f'<circle cx="{x}" cy="{y}" r="10" fill="{BLUE}"/>')
            else:
                marks.append(box(x - 9, y - 2, 18, 4, MUTED, 2))
        marks.append(
            text(
                500,
                y + 6,
                f"{sum(passed)}/3",
                anchor="middle",
                size=18,
                weight=700,
                fill=BLUE if all(passed) else MUTED,
            )
        )
        rows.append((label, *("Met" if ok else "Missed" for ok in passed)))
    y += 47
    marks.extend(
        [
            box(24, y - 6, 492, 1, PALE),
            f'<circle cx="33" cy="{y + 21}" r="8" fill="{BLUE}"/>',
            text(49, y + 27, "Met all cell checks", size=17.5, fill=MUTED),
            box(257, y + 19, 16, 4, MUTED, 2),
            text(283, y + 27, "Missed at least one", size=17.5, fill=MUTED),
        ]
    )
    return Chart(
        "Which results held up in rat cells?",
        f"{len(rows)} of {len(screen)} compounds passed at least twice",
        ("Compound", "Run 2", "Run 3", "Run 4"),
        rows,
        marks,
        y + 51,
        source,
    )

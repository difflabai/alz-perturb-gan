"""Show the full within-comparison screen and the original resveratrol counts."""

from __future__ import annotations

from html import escape

from adverse import DEST
from plot import fmt
from registry import check, read_csv

PANELS = [
    (
        "Digestive symptoms and weight",
        [
            ("gi", "Any digestive disorder"),
            ("diarrhea", "Diarrhea"),
            ("nausea", "Nausea"),
            ("weight_loss", "Weight decrease"),
        ],
    ),
    (
        "Other individual symptoms in the same table",
        [
            ("headache", "Headache"),
            ("fall", "Fall"),
            ("back_pain", "Back pain"),
            ("arthralgia", "Joint pain"),
            ("rash", "Rash"),
        ],
    ),
    (
        "Treatment and follow-up",
        [
            ("serious", "Any serious event"),
            ("stopped_treatment", "Stopped treatment early"),
            ("left_study", "Left the study early"),
            ("death", "Death"),
        ],
    ),
]


def trial_chart(folder):
    rows = {
        r["endpoint"]: r
        for r in read_csv(folder / "symptom_counts.csv")
        if r["trial"] == "us"
    }
    ink, muted, neutral = "#122e41", "#425e73", "#516f85"
    good, bad = "#00796d", "#b03d23"
    spacing = 47
    height = (
        154 + len(PANELS) * 46 + sum(len(block) * spacing for _, block in PANELS) + 83
    )
    svg = []
    alt = []

    def label(x, y, text, px=16, color=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}" font-size="{px}">{escape(text)}</text>'
        )

    def line(x, y, x2, y2, color, width=1):
        svg.append(
            f'<line x1="{x:.2f}" y1="{y}" x2="{x2:.2f}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def scale(x):
        check(-35 <= x <= 45, "Chart bounds")
        return 619 + 4.90 * x

    label(23, 38, "Which events were recorded over 52 weeks?", 27, weight=700)
    label(
        23,
        69,
        "Resveratrol in Alzheimer’s disease   ·   64 assigned resveratrol and 55 assigned placebo",
        18,
        muted,
    )
    label(23, 126, "People affected", 17, muted, 700)
    label(290, 124, "Resveratrol", 16, muted, 700, "middle")
    label(390, 124, "Placebo", 16, muted, 700, "middle")
    label(532, 105, "Fewer", 16, good, 700, "middle")
    label(714, 105, "More", 16, bad, 700, "middle")
    label(939, 111, "Per 100 people", 16, muted, 700, "middle")
    label(939, 133, "(95% interval)", 15, muted, 400, "middle")
    for x in range(-30, 41, 10):
        label(scale(x), 134, str(x).replace("-", "−"), 15, muted, 400, "middle")
    y = 154
    for title, block in PANELS:
        svg.append(
            f'<rect x="12" y="{y}" width="1036" height="38" rx="6" fill="#e1ebf0"/>'
        )
        label(23, y + 26, title, 19, ink, 700)
        y += 42
        for x in range(-30, 41, 10):
            line(
                scale(x),
                y,
                scale(x),
                y + spacing * len(block),
                "#758e9b" if x == 0 else "#deeaef",
                2 if x == 0 else 1,
            )
        for key, name in block:
            r = rows[key]
            x, lo, hi = [float(r[k]) for k in ("difference_pp", "low_pp", "high_pp")]
            a, b = [r[k] for k in ("treated", "control")]
            check(
                (r["n_treated"], r["n_control"]) == ("64", "55"),
                "Different denominator",
            )
            cy = y + spacing // 2
            label(
                23,
                cy + 6,
                name,
                17,
                ink,
                700 if key in {"gi", "diarrhea", "weight_loss"} else 400,
            )
            label(290, cy + 6, a, 17, ink, 400, "middle")
            label(390, cy + 6, b, 17, ink, 400, "middle")
            color = bad if lo > 0 else good if hi < 0 else neutral
            line(scale(lo), cy, scale(hi), cy, color, 3)
            for v in (lo, hi):
                line(scale(v), cy - 6, scale(v), cy + 6, color, 2)
            svg.append(
                f'<circle cx="{scale(x):.2f}" cy="{cy}" r="5.2" fill="{color}" stroke="#f9fbfc" stroke-width="1"/>'
            )
            label(939, cy, fmt(x), 18, color, 700, "middle")
            label(939, cy + 17, f"({fmt(lo)} to {fmt(hi)})", 14, muted, 400, "middle")
            alt.append(
                f"{name}, {a} vs {b}, {fmt(x)} per 100 (95% interval {fmt(lo)} to {fmt(hi)})."
            )
            y += spacing
            line(22, y, 1034, y, "#dfe8ed")
        y += 4
    label(
        23,
        y + 28,
        "Dots show the difference in observed risk. Lines show 95% intervals before correction for testing many outcomes.",
        16,
        muted,
    )
    label(
        23,
        y + 55,
        "The same person can appear in several rows. Events include those judged unrelated to treatment.",
        16,
        muted,
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" viewBox="0 0 1060 {height}" role="img" aria-labelledby="title desc">',
            '<title id="title">Reported events in the US Alzheimer’s trial of resveratrol</title>',
            '<desc id="desc">' + escape(" ".join(alt)) + "</desc>",
            f'<rect width="1060" height="{height}" rx="12" fill="#f9fbfc"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
            *svg,
            "</g>",
            "</svg>",
            "",
        ]
    )


def describe(folder):
    rows = read_csv(folder / "adjusted.csv")
    comparisons = {r["comparison"]: r for r in read_csv(folder / "comparison.csv")}
    report = [
        "# Which event counts differ after accounting for multiple comparisons?",
        "",
        "[Interpretation and missing information](README.md) · [Selection plan](PLAN.md) · [Numbers and exact probabilities](adjusted.csv) · [All comparison totals](comparison.csv)",
        "",
        "Each link leads to the original trial record. The first arm is on the left. Higher numbers mean more people in that arm experienced the event. Some comparisons had two active treatments. The studies differed in follow-up, thresholds and reporting. Do not add counts or rank treatments across rows.",
        "",
        "We show every term with Holm-adjusted P below 0.05 within a treatment pair. All came from the registry’s **other** event tables. The intervals describe one comparison at a time. **Full search** indicates whether adjusted P stayed below 0.05 over all 9,707 tests. The size threshold was five people per 100 for these terms.",
    ]
    for title, keep in [
        (
            "More people affected, meeting the size threshold",
            lambda r: r["size"] == "1" and float(r["difference_pp"]) > 0,
        ),
        (
            "Fewer people affected, meeting the size threshold",
            lambda r: r["size"] == "1" and float(r["difference_pp"]) < 0,
        ),
        ("Differences below the size threshold", lambda r: r["size"] == "0"),
    ]:
        selected = [r for r in rows if keep(r)]
        report.extend(
            [
                "",
                f"## {title} ({len(selected)})",
                "",
                "| Comparison | Event | People | Difference per 100 (95% interval) | Within pair, adjusted P | Full search |",
                "|---|---|---|---|---|---|",
            ]
        )
        for r in selected:
            check(
                r["kind"] == "other" and float(r["pair_holm"]) < 0.05,
                "Unexpected selection",
            )
            meta = comparisons[r["comparison"]]
            url = "https://clinicaltrials.gov/study/" + meta["nct_id"] + "?tab=results"
            agent = meta["treated_arm"] + " vs " + meta["control_arm"]
            arm = f"{r['treated']}/{r['n_treated']} vs {r['control']}/{r['n_control']}"
            x, lo, hi = [
                fmt(float(r[k])) for k in ("difference_pp", "low_pp", "high_pp")
            ]
            event = escape(r["term"])
            p = float(r["pair_holm"])
            mark = "Yes" if float(r["all_holm"]) < 0.05 else "No"
            pt = "&lt;0.0001" if p < 1e-4 else f"{p:.4f}"
            report.append(
                f"| [{agent}]({url}) | {event} | {arm} | {x} ({lo} to {hi}) | {pt} | {mark} |"
            )
    return "\n".join([*report, ""])


def render(folder):
    (folder / "symptoms.svg").write_text(trial_chart(folder), encoding="utf-8")
    (folder / "RESULTS.md").write_text(describe(folder), encoding="utf-8")


if __name__ == "__main__":
    render(DEST)

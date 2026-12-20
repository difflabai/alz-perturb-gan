"""Show the location of first observed signals in the fixed drug orderings."""

import argparse
from html import escape

import context_rank as r
from context_data import HERE, OUT, D, read

PLOT = HERE.parents[2] / "docs/cell-context.svg"
OTHER = {
    "copd": ("Alternate rule", r.REVERSE[r.cd.MODEL]),
    "osteo": ("Four genes", "breakdown_best"),
    "alz": ("First lab test", "First measured test"),
}[D]


def positions():
    t = r.primary(r.frozen())
    q = read(OUT / "choices.csv")
    result = []
    for title, rule in [
        ("ParticleGAN", r.MAIN),
        ("Measured", r.COMBO[r.cd.DIRECT]),
        ("Reduced", r.COMBO[r.cd.PROJ]),
        ("Chemistry", "Chemistry"),
        OTHER,
    ]:
        picks = q[q.rule.eq(rule)].sort_values("rank")
        if picks["rank"].tolist() != list(range(1, 11)):
            raise ValueError("Changed shortlist")
        hit = picks.outcome.eq("pass")
        if rule == "First measured test":
            if not hit.any():
                raise ValueError("Check supporting lab reading")
            first = int(picks.loc[hit, "rank"].min())
        else:
            x = t[t.rule.eq(rule)]
            a = read(r.WIDE / "outcomes.csv").set_index("key", verify_integrity=True)
            w = x[x.key.map(a.outcome).eq("pass")]
            first = int(w["rank"].min())
        seq = picks.outcome.tolist()
        if (
            not set(seq).issubset({"pass", "fail", "unknown"})
            or (first <= 10) != (hit.any())
            or first <= 10
            and seq[first - 1] != "pass"
        ):
            raise ValueError("Missing position")
        result.append((title, seq, first))
    return result


def draw(rows):
    endpoint = {
        "copd": "growth signals",
        "osteo": "formation warnings",
        "alz": "repeat signals",
    }[D]
    n = r.COUNTS[D][1]
    heading = {
        "copd": "When did a growth signal appear?",
        "osteo": "When did we spot a warning?",
        "alz": "Which choices held up?",
    }[D]
    desc = " ".join(
        f"{title} found {seq[:5].count('pass')} {endpoint} in the first five. The first was at rank {first}."
        for title, seq, first in rows
    )
    color = "#154C59"
    amber = "#A94B0F"
    code = {
        "pass": amber if D == "osteo" else "#036E65",
        "fail": "#B5C5CE",
        "unknown": "#F2D683",
    }
    canvas = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" viewBox="0 0 470 336" width="752" height="538" font-family="Arial, Liberation Sans, sans-serif">',
        f'<title id="title">{heading}</title><desc id="desc">{escape(desc)}</desc>',
        '<rect width="470" height="336" rx="12" fill="#F9FBFB"/>',
    ]

    def label(x, y, s, size=14, weight=400, fill=color, anchor="start"):
        canvas.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape(str(s))}</text>'
        )

    def block(x, y, c, w=19):
        canvas.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{w}" rx="4" stroke="#607C88" stroke-width="0.7" fill="{c}"/>'
        )

    label(16, 30, heading, 22, 700)
    label(16, 55, f"Same {n:,} compounds. Each square is one choice.", 15)
    canvas.append(
        '<rect x="139" y="71" width="125" height="198" rx="7" fill="#DAEAE7"/>'
    )
    label(201.5, 91, "First five", 14, 700, anchor="middle")
    label(328.5, 91, "Next five", 14, 700, anchor="middle")
    label(427, 91, "First hit", 14, 700, anchor="middle")
    for i, (title, seq, first) in enumerate(rows):
        y = 103 + i * 33
        label(16, y + 15, title, 16, 700 if i == 0 else 400)
        for j, value in enumerate(seq):
            x = 144 + j * 24 + 8 * (j // 5)
            block(x, y, code[value])
            if value == "pass":
                label(x + 9.5, y + 14, "!", 14, 700, "#FFFFFF", "middle")
            elif value == "unknown":
                label(x + 9.5, y + 14, "?", 14, 700, color, "middle")
        label(427, y + 16, str(first), 16, 700, anchor="middle")
    hit_label = {
        "copd": "Higher growth",
        "osteo": "Low marker",
        "alz": "Repeat signal",
    }[D]
    block(17, 282, code["pass"], 15)
    label(24.5, 294, "!", 12, 700, "white", "middle")
    label(39, 295, hit_label, 14, 600)
    block(163, 282, code["fail"], 15)
    label(186, 295, "Miss", 14, 600)
    if any("unknown" in seq for _, seq, _ in rows):
        block(263, 282, code["unknown"], 15)
        label(270.5, 294, "?", 12, 700, anchor="middle")
        label(286, 295, "Unknown", 14, 600)
    label(
        16,
        320,
        {
            "copd": "The alternate rule’s first hit failed a fresh test.",
            "osteo": "The four-gene rule missed both when we dropped one gene.",
            "alz": "The lab rule needs one reading before it can choose.",
        }[D],
        14,
        500,
    )
    return "\n".join([*canvas, "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    rows = positions()
    svg = draw(rows)
    if args.check:
        if PLOT.read_text() != svg:
            raise ValueError("Changed plot")
    else:
        PLOT.write_text(svg)
    print([(k, v) for k, _, v in rows])

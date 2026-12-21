"""Show how many confirmed lab passes could have reached the original lists."""

import csv
from pathlib import Path

from .comparators_chart import GRAY, INK, OCHRE, TEAL, Canvas

P = Path(__file__).parent / "attainable"


def render():
    with (P / "summary.csv").open(encoding="utf-8") as f:
        counts = {
            (r["panel"], r["outcome"]): {
                k: int(v) for k, v in r.items() if k not in ("panel", "outcome", "fold")
            }
            for r in csv.DictReader(f)
            if r["fold"] == "-1"
        }
    a = counts["all", "pass"]
    n = counts["all", "any"]
    b = counts["familiar", "pass"]
    name, case, detail = {
        1099: (
            "COPD",
            "Only vorinostat could reach the top five.",
            "Quinestrol and semaxanib were out of reach.",
        ),
        1476: (
            "Osteoporosis",
            "Cortisone acetate could never qualify.",
            "It was the only familiar compound that passed.",
        ),
        972: (
            "Alzheimer’s",
            "Neither familiar tau hit could qualify.",
            "They were nifedipine and daunorubicin.",
        ),
    }[n["n"]]
    if (
        a["initial"] != a["either"]
        or n["undecided"] != 0
        or a["final"] > a["either"]
        or b["final"] != 0
    ):
        raise ValueError("Check proof and selections")
    title = f"{name} · Which hits could reach the top five?"
    desc = f"Of {a['n']} lab passes, {a['possible']} could reach a top five under some mix of 16 inputs. The starting rules reached {a['initial']} passes. ParticleGAN added none. Its final list kept {a['final']}. {case} {detail}"
    c = Canvas(523, title, desc)
    c.text(20, 36, "Which hits could we have picked?", 26, 700)
    c.text(20, 68, name + "  ·  Four lists of five compounds", 20, 700, TEAL)
    c.text(20, 101, "Each bar counts distinct compounds that passed.", 20, 400, GRAY)
    for i, (tag, amount, color) in enumerate(
        [
            ("Passed the later lab tests", a["n"], INK),
            ("Could reach a top five with some weights", a["possible"], TEAL),
            ("Appeared on a starting list", a["initial"], TEAL),
            ("After adding ParticleGAN proposals", a["either"], TEAL),
            ("On the final list of 20", a["final"], INK),
        ]
    ):
        y = 140 + i * 59
        c.text(20, y, tag, 20, 700, color)
        c.text(462, y + 13, amount, 24, 700, color)
        width = 425 * amount / a["n"]
        c.parts.extend(
            [
                f'<rect x="20" y="{y + 10}" width="425" height="15" rx="3" fill="#dce7eb"/>',
                f'<rect x="20" y="{y + 10}" width="{width:.2f}" height="15" rx="3" fill="{color}"/>',
            ]
        )
    c.rule(421)
    c.text(20, 451, "Among previously identified compounds", 20, 700, GRAY)
    c.text(20, 480, case, 22, 700, OCHRE)
    c.text(20, 509, detail, 20, 400, INK)
    return c.finish()

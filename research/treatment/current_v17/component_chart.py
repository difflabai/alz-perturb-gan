"""Compare the fixed 20 picks before and after the component change."""

import argparse
import html
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "components"
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
OUT = HERE.parents[2] / "docs/test-components.svg"
ROWS = [
    ("Earlier ParticleGAN", "Earlier model"),
    ("Original inputs / ParticleGAN", "New labels"),
    ("Starting winner", "Starting rule"),
    ("ParticleGAN", "Combined model"),
    ("Centered / ParticleGAN", "Centered inputs"),
    ("Minimum Full forest", "Weakest test"),
]
TITLES = {
    "copd": (
        "Both airway tests",
        "Twelve of 20 passed both checks.",
        "A forest using the first set of inputs got 16.",
    ),
    "osteo": (
        "Bone target and controls",
        "Six of 20 passed all three checks.",
        "The starting rule picked the same 20.",
    ),
    "alz": (
        "Tau and interference",
        "Eleven passed. Nine remain unclear.",
        "All 20 changed the tau reading.",
    ),
}
EXPECTED = {"copd": (12, 0), "osteo": (6, 0), "alz": (11, 9)}


def read():
    x = pd.read_csv(P / "chosen.csv.gz")
    u = pd.read_csv(P / "orders.csv.gz")
    a = u[u.subset.eq("Full") & u.fraction.eq(1)].set_index(
        "rule", verify_integrity=True
    )
    return x[x.fraction.eq(1)], a


def counts(x, a):
    calls = [k for k in x if k.endswith("_call")]
    if len(calls) != (3 if D == "osteo" else 2):
        raise ValueError("Number of checks")
    rows = []
    for tag, k in ROWS:
        t = x[x.rule.eq(tag)]
        if (
            sorted(zip(t.fold, t.position, strict=True))
            != [(j, i) for j in range(4) for i in range(1, 6)]
            or t.key.nunique() != 20
        ):
            raise ValueError("Lost pick")
        p = t[calls].eq("pass").all(axis=1)
        m = t[calls].eq("fail").any(axis=1)
        if (
            not t.result.eq("pass").equals(p)
            or not t.result.eq("fail").equals(m)
            or not t.result.eq("unknown").equals(~(p | m))
        ):
            raise ValueError("Changed control")
        result = (int(p.sum()), int((~(p | m)).sum()), int(m.sum()))
        if result != tuple(a.loc[tag, ["hits", "unknown", "failed"]]):
            raise ValueError("Mismatch")
        if tag == "ParticleGAN" and (result[:2] != EXPECTED[D] or t.phase4.any()):
            raise ValueError("Changed shortlist")
        rows.append((k, *result))
    if D == "osteo" and set(x.key[x.rule.eq("ParticleGAN")]) != set(
        x.key[x.rule.eq("Starting winner")]
    ):
        raise ValueError("Shortlists differ")
    if D == "alz" and not x.loc[x.rule.eq("ParticleGAN"), "1460_call"].eq("pass").all():
        raise ValueError("Tau responses changed")
    if D == "copd" and a.at["Forest", "hits"] != 16:
        raise ValueError("Control changed")
    return rows


def chart():
    rows = counts(*read())
    title, line1, line2 = TITLES[D]
    desc = ". ".join(
        f"{k} found {p} passes, {u} unclear results and {f} misses"
        for k, p, u, f in rows
    )
    ink, good, amber, muted = "#143e45", "#06675a", "#915009", "#49616a"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="672" height="609" viewBox="0 0 448 406" font-family="Arial, sans-serif" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">20 compounds each. {desc}. A pass is a laboratory result.</desc>',
        '<rect width="448" height="406" rx="12" fill="#f1f7f6"/>',
    ]

    def txt(x, y, t, size=17, bold=False, col=ink, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}" text-anchor="{align}">{html.escape(str(t))}</text>'
        )

    txt(16, 33, title, 22, True)
    txt(16, 60, "What happened to each list of 20 compounds?", 17)
    txt(16, 95, "How we chose", 16, True)
    for x, k, color in [
        (216, "Passed", good),
        (308, "Unclear", amber),
        (400, "Missed", muted),
    ]:
        txt(x, 95, k, 16, True, color, "middle")
    for i, (name, pass_, unclear, miss) in enumerate(rows):
        y = 127 + 32 * i
        main = i == 3
        if main:
            svg.append(
                f'<rect x="8" y="{y - 21}" width="432" height="30" rx="5" fill="#d5e9e3"/>'
            )
        txt(16, y, name, 16, main)
        for x, n, col in [
            (216, pass_, good),
            (308, unclear, amber),
            (400, miss, muted),
        ]:
            txt(x, y, n, 18, main, col, "middle")
            svg.append(
                f'<rect x="{x - 30}" y="{y + 4}" width="{n * 3}" height="3" rx="1" fill="{col}"/>'
            )
    txt(16, 332, line1, 18, True)
    txt(16, 357, line2, 17, True)
    txt(16, 387, "No patient outcomes were measured in this test.", 15, False, muted)
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    s = chart()
    if p.parse_args().check:
        if s != OUT.read_text():
            raise ValueError("Stale figure")
    else:
        OUT.write_text(s)

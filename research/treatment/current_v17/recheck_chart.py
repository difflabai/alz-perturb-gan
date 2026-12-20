"""Check all twenty positions before plotting the same units in every study."""

import argparse
import html
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "recheck"
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
OUT = HERE.parents[2] / "docs/matched-retests.svg"
NAMES = [
    ("Deposited score", "Lab score"),
    ("First logistic", "First test model"),
    ("Forest", "Random forest"),
    ("Starting winner", "Starting rule"),
    ("ParticleGAN", "ParticleGAN"),
    ("Without first / ParticleGAN", "No first test"),
]
TITLES = {
    "copd": (
        "Both airway checks",
        "1,099",
        "14 passed. Nine also had two clear",
        "readings in the first screen.",
    ),
    "osteo": (
        "Bone signal and controls",
        "1,476",
        "19 changed the target reading.",
        "Only three cleared both controls.",
    ),
    "alz": (
        "Tau signal and interference",
        "972",
        "All 20 changed the tau reading.",
        "The control left nine unclear.",
    ),
}


def counts():
    q = pd.read_csv(P / "orders.csv.gz")
    u = q[q.subset.eq("Full") & q.fraction.eq(1)].set_index(
        "rule", verify_integrity=True
    )
    x = pd.read_csv(P / "results.csv.gz")
    x = x[x.include].set_index("key", verify_integrity=True)
    selected = pd.read_csv(P / "chosen.csv.gz")
    out = []
    for k, alias in NAMES:
        row = u.loc[k]
        v = selected[selected.rule.eq(k) & selected.fraction.eq(1)]
        if (
            not v.key.is_unique
            or not v.groupby("fold")
            .position.apply(lambda p: sorted(p) == [1, 2, 3, 4, 5])
            .all()
            or len(v) != 20
        ):
            raise ValueError("Different shortlist")
        z = x.loc[v.key]
        if (
            row.n != len(x)
            or not (z.sid.to_numpy() == v.sid.to_numpy()).all()
            or not (z.result.to_numpy() == v.result.to_numpy()).all()
        ):
            raise ValueError("Different submission")
        n = tuple(int(z.result.eq(t).sum()) for t in ["pass", "unknown", "fail"])
        if sum(n) != 20 or n != (row.hits, row.unknown, row.failed):
            raise ValueError("Different grades")
        if k == "ParticleGAN":
            if z.phase4.any() or z.previous.notna().any():
                raise ValueError("Medicine list changed")
            if D == "copd":
                facts = (n[0], z.updated_joint.eq("pass").sum())
            elif D == "osteo":
                facts = (z["624132_call"].eq("pass").sum(), n[0])
            else:
                facts = (z["1460_call"].eq("pass").sum(), n[1])
            if facts != {"copd": (14, 9), "osteo": (19, 3), "alz": (20, 9)}[D]:
                raise ValueError("Caption changed")
        out.append((alias, n))
    if f"{len(x):,}" != TITLES[D][1]:
        raise ValueError("Unexpected panel")
    return out


def chart():
    rows = counts()
    title, total, a, b = TITLES[D]
    ink = "#153f47"
    yes = "#07695d"
    open_ = "#90530a"
    failed = "#526573"
    info = ". ".join(
        f"{k} got {u} passes, {v} unclear and {w} misses" for k, (u, v, w) in rows
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="654" height="633" viewBox="0 0 436 422" role="img" aria-labelledby="title desc" font-family="Arial, sans-serif">',
        f'<title id="title">{title}</title><desc id="desc">20 picks from {total} compounds. {info}. No first test means ParticleGAN without the first reading.</desc>',
        '<rect x="0" y="0" width="436" height="422" rx="12" fill="#f1f7f6"/>',
    ]

    def txt(x, y, t, size=17, bold=False, color=ink, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{anchor}">{html.escape(str(t))}</text>'
        )

    txt(17, 34, title, 23, True)
    txt(17, 61, f"20 picks from {total} compounds per rule", 17)
    for i, (color, label) in enumerate(
        [(yes, "Pass"), (open_, "Unclear"), (failed, "Miss")]
    ):
        txt([197, 294, 384][i], 101, label, 17, True, color, "middle")
    txt(17, 101, "How we chose", 16, True)
    for j, (name, n) in enumerate(rows):
        y = 133 + j * 34
        main = name == "ParticleGAN"
        if main:
            svg.append(
                f'<rect x="8" y="{y - 23}" width="420" height="32" rx="6" fill="#d0e9e2"/>'
            )
        txt(17, y, name, 17, main)
        for x, c, col in zip([197, 294, 384], n, [yes, open_, failed], strict=True):
            txt(x, y, c, 18, main, col, "middle")
            svg.append(
                f'<path d="M{x - 35},{y + 5}h70" stroke="#d5e2e3" stroke-width="3.8"/>'
            )
            if c:
                svg.append(
                    f'<path d="M{x - 35},{y + 5}h{3.5 * c}" stroke="{col}" stroke-width="3.8"/>'
                )
    txt(17, 339, "For ParticleGAN with the first test", 16, True, yes)
    txt(17, 364, a, 18, True)
    txt(17, 387, b, 18, True)
    txt(17, 411, "These lab results cannot show clinical benefit.", 15, False, failed)
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    s = chart()
    if p.parse_args().check:
        if OUT.read_text() != s:
            raise ValueError("Stale chart")
    else:
        OUT.write_text(s)

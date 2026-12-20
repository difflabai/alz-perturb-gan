"""A pairwise ranking check and a fixed-capacity shortlist answer different questions."""

import argparse
from html import escape

import numpy as np

import paired_fit as a
from paired_fit import MAIN, ROOT, D, s

PATH = s.ROOT.parents[1] / "docs" / "paired-models.svg"
TASK = {
    "copd": "Two donors with higher airway growth",
    "osteo": "Low bone cell activity on either reading",
    "alz": "Lower tau ratio with energy preserved",
}[D]
KIND = "warnings" if D == "osteo" else "signals"


def results():
    z = s.table(ROOT / (KIND + "_summary.csv"))
    v = z[z.fraction.eq(1)].set_index("rule", verify_integrity=True)
    t = s.table(s.WIDE / "outcomes.csv").set_index("key", verify_integrity=True)
    picks = s.table(ROOT / (KIND + "_result.csv.gz"))
    actual = t.flag if KIND == "warnings" else t.slot
    rows = []
    for k, name in [
        (MAIN, "ParticleGAN E22"),
        (a.RIDGE, "Starting model"),
        (a.SQUARE, "Direct training"),
        (a.NOCELL, "E22, no CellGemma"),
    ]:
        q = picks[picks.fraction.eq(1) & picks.rule.eq(k)]
        r = v.loc[k]
        if not (
            q.key.is_unique
            and len(q) == r.places == 20
            and np.array_equal(q.groupby("fold").size(), [5] * 4)
            and actual.loc[q.key].sum() == q.hit.sum() == r.hits
            and r.signals == actual.sum()
            and r.n == len(t)
        ):
            raise ValueError("Inconsistent shortlist")
        rows.append((name, r.correct, int(r.hits)))
    return len(t), int(actual.sum()), rows


def svg(n, total, rows):
    title = "Did the top 20 deliver?"
    detail = f"{total} of {n:,} compounds met this lab test."
    alt = (
        TASK
        + ". "
        + detail
        + " "
        + " ".join(
            f"{name} ordered {score:.1%} of pairs correctly and found {hits} in 20."
            for name, score, hits in rows
        )
    )
    v = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="t d" viewBox="0 0 420 380" width="630" height="570" font-family="Arial, Liberation Sans, sans-serif">',
        f'<title id="t">{title}</title><desc id="d">{escape(alt)}</desc>',
        '<rect width="420" height="380" rx="12" fill="#F5F9F8"/>',
    ]

    def text(x, y, line, r=16, b=False, fill="#143F47", align="start"):
        v.append(
            f'<text x="{x}" y="{y}" font-size="{r}" font-weight="{700 if b else 400}" fill="{fill}" text-anchor="{align}">{escape(line)}</text>'
        )

    text(17, 33, title, 24, True)
    text(17, 61, TASK, 17, True)
    text(17, 84, detail)
    for i, name in enumerate(["How we picked", "Pairs right", "In 20"]):
        text([17, 264, 382][i], 123, name, 16, True, align="middle" if i else "start")
    for k, (name, score, hits) in enumerate(rows):
        y = 155 + 42 * k
        color = "#94450E" if k == 0 else "#006961"
        text(17, y, name, 16, k == 0)
        v.append(
            f'<rect x="215" y="{y - 15}" width="98" height="18" rx="4" fill="#DFEAE8"/><rect x="215" y="{y - 15}" width="{score * 98:.3f}" height="18" rx="4" fill="#B8D8CF"/>'
        )
        text(264, y, f"{score:.1%}", 16, True, align="middle")
        text(382, y, str(hits), 19, True, color, "middle")
    v.append('<path d="M17 302 H403" stroke="#b5cbc8"/>')
    text(17, 326, "A pair contains one match and one miss.", 16, True)
    text(17, 348, "A coin flip gets 50% of pairs right.")
    text(17, 369, "We also counted matches in 20 lab checks.")
    return ("\n".join(v) + "\n</svg>\n").encode()


def run(check):
    result = svg(*results())
    if check:
        if PATH.read_bytes() != result:
            raise ValueError("Stale comparison")
    else:
        PATH.write_bytes(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

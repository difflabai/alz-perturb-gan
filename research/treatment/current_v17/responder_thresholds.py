"""Check thresholds in other reports, without adding model inputs or trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_check as counts
    from outside_search import rows, save, stamp, write
    from responder_screen import HERE, OUT
require_local(counts)
DEST = OUT / "thresholds.csv"
INDEX = OUT / "thresholds.json"


def sections(edge):
    if len(edge) == 0:
        raise ValueError("No edges")
    return np.split(edge, np.flatnonzero(np.diff(edge) > 1) + 1)


def centers(mask):
    return np.array([x.mean() for x in sections(np.flatnonzero(mask))])


ARTICLE = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC7967962.1/13195_2021_795_Fig3_HTML.jpg"
)
SHA = "adfda1ee59d231854255a0497d32249e039c916992878a3a7aff0ae031aaebf6"


def share(z, k):
    yes = z[:k].sum()
    no = z[k:].sum()
    if k <= 0 or k >= len(z) or min(z) <= 1:
        raise ValueError("Check cut")
    # Opposite shifts of one count-axis unit per bar maximize the change in the ratio.
    return (
        100 * yes / (yes + no),
        100 * (yes - k) / (yes - k + no + len(z) - k),
        100 * (yes + k) / (yes + k + no - len(z) + k),
    )


def extract(source, data):
    if len(data["categories"]) != 14:
        raise ValueError("Check original comparisons")
    with Image.open(source) as im:
        a = np.array(im.convert("L"))
    if a.shape != (341, 709):
        raise ValueError("Different figure")
    axis = centers((a[:, 42:46] < 180).mean(axis=1) > 0.7)
    if len(axis) != 5 or not np.allclose(np.diff(axis), 79.25, rtol=0, atol=1):
        raise ValueError("Check axis")
    top = []
    for x in [82, 126, 211, 255, 345, 388, 480, 522, 608, 653]:
        vals = a[:, x : x + 15]
        block = max(sections(np.flatnonzero((vals < 213).mean(axis=1) > 0.7)), key=len)
        if abs(block[-1] - axis[-1]) > 1 or len(block) < 11:
            raise ValueError("Bar")
        # Grey placebo precedes black active in every pair.
        if not (
            105 < np.median(vals[block]) < 205
            if len(top) % 2 == 0
            else np.median(vals[block]) < 20
        ):
            raise ValueError("Group order")
        top.append((axis[-1] - block[0]) * 200 / (axis[-1] - axis[0]))
    placebo, drug = np.array(top).reshape(5, 2).T
    out = []
    for vals, assigned, complete in [(drug, 408, 81.9), (placebo, 410, 83.9)]:
        # Outcomes may be missing or collected after treatment ends.
        if (
            vals.sum() + len(vals) >= assigned
            or abs(vals.sum() - assigned * complete / 100) > len(vals) + 2
        ):
            raise ValueError("Check figure totals")
    for cut, name in [(2, "better"), (3, "no decline")]:
        x, xlo, xhi = share(drug, cut)
        y, ylo, yhi = share(placebo, cut)
        out.append(
            {
                "category": name,
                "drug_pct_estimate": x,
                "placebo_pct_estimate": y,
                "gap_estimate": x - y,
                "reading_low": xlo - yhi,
                "reading_high": xhi - ylo,
                "drug_bar_total_estimate": drug.sum(),
                "placebo_bar_total_estimate": placebo.sum(),
                "drug_assigned": 408,
                "placebo_assigned": 410,
                "drug_pct_completed": 81.9,
                "placebo_pct_completed": 83.9,
            }
        )
    return out


def manifest():
    return {
        "article": ARTICLE,
        "source_sha256": SHA,
        "inputs": {
            p.relative_to(HERE).as_posix(): stamp(p)
            for p in [
                HERE / "RESPONDERS_THRESHOLDS_PLAN.md",
                Path(__file__),
                OUT / "checks.json",
                DEST,
            ]
        },
    }


def locked():
    counts.locked()
    if json.loads(INDEX.read_text()) != manifest():
        raise ValueError("Changed thresholds")
    return rows(DEST)


def run(source, check):
    if not source:
        if not check:
            raise ValueError("Supply the published file")
        return locked()
    if stamp(source) != SHA:
        raise ValueError("Wrong source")
    result = extract(source, counts.locked())
    save(DEST, result, check)
    write(
        INDEX, (json.dumps(manifest(), indent=2, sort_keys=True) + "\n").encode(), check
    )
    return locked()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))

"""Hold masked responses fixed while comparing separate class fits across three tissues."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from catalog import HERE, publish
from genotype import book, compare, measured, table
from inference import decoded, masked, predictions, project_inputs, vectors
from ranking import combined


def current(src, kind):
    return src / "current_v17" if kind == "osteoclast" else src


def substituted(kind, folder, profile):
    from contrast import alternative

    refs = vectors(kind, folder, profile)
    data = alternative(current(folder, kind))
    if kind != "osteoclast":
        keep = data[profile + "-empirical"] != 0
        cols = [profile + "-22", profile + "-251"]
        data = data.loc[keep, cols]
        assert len(data) == 256
    else:
        data = data.filter(regex=r"-(22|251)$")
        assert len(data.columns) == 6
    assert data.index.equals(refs["v17"].index)
    return {**refs, "v17": data.mean(axis=1)}


def assays(folder):
    book6 = book(folder, 6)
    try:
        x = measured(table(book6, "Fig4i"))
    finally:
        book6.close()
    assert len(x) == 16224
    drugs = pd.read_csv(HERE / "neurons.csv.gz", index_col="gene")
    _, _, disease = compare(drugs, x, substituted)
    return disease.assign(rule=disease.rule.replace({"v17": "separate"}))


def analyze(lung, bone, assay, long, write):
    sources, manifest = project_inputs(lung, bone)
    publish("inputs", manifest, False)
    checks = []
    for kind, root in sources.items():
        path = current(root, kind) / "independent_directions.csv"
        checks.append(
            {
                "project": kind,
                "file": str(path.relative_to(path.parents[3])),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    publish("independent_inputs", pd.DataFrame(checks), write and not long)
    publish("independent_disease", assays(assay), write and not long)
    dest = HERE / "extended" if long else HERE
    prefix = "extended/" if long else ""
    data, stats = decoded(dest, sources, masked(sources, 8192 if long else 320))
    publish(prefix + "draw_stats", stats, False)
    scores, matches, _ = predictions(data, sources, substituted)
    publish(prefix + "retrieval", matches, False)
    old = pd.read_csv(dest / "projections.csv")
    controls = [s for s in old if not s.startswith("v17")]
    pd.testing.assert_frame_equal(
        scores[controls].astype({"seed": str}),
        old[controls].astype({"seed": str}),
        check_dtype=False,
        rtol=1e-6,
        atol=1e-8,
    )
    scores = scores.assign(separate=scores["v17"], separate_n=scores["v17_n"])
    cols = ["project", "profile", "seed", "name", "separate", "separate_n"]
    publish(prefix + "independent_projections", scores[cols], write)
    for name, d in zip(["ordering", "ranks", "omit"], combined(scores), strict=True):
        z = d.loc[d.rule.eq("v17")].assign(rule="separate")
        publish(prefix + "independent_" + name, z, write)
        if name == "ordering":
            print(z.drop(columns=["scores", "ties"]).round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lung", type=Path)
    p.add_argument("bone", type=Path)
    p.add_argument("assay", type=Path)
    p.add_argument("--long", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    analyze(args.lung, args.bone, args.assay, args.long, args.write)

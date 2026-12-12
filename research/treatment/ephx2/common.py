"""Compare both capped responses and all full-RNA directions on shared genes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from catalog import HERE, publish
from genotype import measured
from inference import SEEDS, decoded, masked, project_inputs, unit
from mouse import book, table
from ranking import evaluate, panel

HASHES = {
    "neuron": "b699bb4b26f7ace0f87aebd64328ef64626825deb5df583840aaa61987270be2",
    "osteoclast": "c1df3ee0bc60f25d179d0fe798dd1d08698d9581f96eef0b5e09637eb96e085b",
    "basal": "7a3e3954173b98138df8843874dd90da09a296bc4e4e206cb984dfff01734db9",
}
METHODS = ("direct", "empirical", "conditional", "separate")
LENGTHS = (320, 8192)


def full_frames(lung, bone):
    frames = {}
    for project, root in [
        ("neuron", HERE.parent),
        ("basal", lung / "research/treatment"),
        ("osteoclast", bone / "research/treatment"),
    ]:
        f = root / "current_v17/recon_vectors.csv.gz"
        if hashlib.sha256(f.read_bytes()).hexdigest() != HASHES[project]:
            raise ValueError(project)
        x = pd.read_csv(f, index_col="gene")
        assert x.index.is_unique and np.isfinite(x.to_numpy()).all()
        frames[project] = x
    return frames


def controls(frame, project, profile):
    # The two osteoclast profiles use a common maturation reference.
    if project == "osteoclast":
        use = ("fold0", "fold1", "fold2")
    else:
        use = (profile,)
    return pd.DataFrame(
        {
            rule: -frame[[p + "-" + rule for p in use]].mean(1, skipna=False)
            for rule in METHODS
        }
    )


def mean_response(draws, omit=None):
    keep = [s for s in SEEDS if s != omit]
    if set(draws) != set(SEEDS) or (omit is not None and omit not in SEEDS):
        raise ValueError("Incomplete seed configuration")
    return sum(draws[s] for s in keep) / len(keep)


def center(x):
    return x.sub(x.mean(1), axis=0)


def scores(x, y):
    genes = x.index.intersection(y.index)
    if not (len(genes) and x.index.is_unique and y.index.is_unique):
        raise ValueError("Gene mapping")
    response = unit(x.loc[genes].to_numpy().T)
    ref = unit(y.loc[genes].to_numpy().T)
    return pd.DataFrame(response @ ref.T, index=x.columns, columns=y.columns), len(
        genes
    )


def cross_identify(queries, targets):
    rows = []
    for s in SEEDS:
        x = center(queries[s])
        y = center(mean_response(targets, s))
        if not x.index.equals(y.index) or set(x) != set(y):
            raise ValueError("Inconsistent draws")
        z, _ = scores(x, y)
        for k, row in z.iterrows():
            different = row.drop(k).max()
            rows.append(
                {
                    "seed": s,
                    "name": k,
                    "same": row[k],
                    "other": different,
                    "match": row[k] > different + 1e-12,
                }
            )
    return pd.DataFrame(rows)


def summarize(inputs, meta):
    rows = []
    ranks = []
    for key, group in inputs.groupby(
        ["cap", "project", "centered", "omit", "rule"], sort=False
    ):
        t = group.pivot(index="name", columns="profile", values="cosine")
        info, order, _ = evaluate(t, meta)
        label = dict(
            zip(["cap", "project", "centered", "omit", "rule"], key, strict=True)
        )
        ec = order.set_index("name").loc["EC5026"]
        rows.append(
            dict(
                **label,
                **info,
                ec_rank=ec["rank"],
                ec_score=ec.score,
                ec_min=ec.min_by_profile,
            )
        )
        ranks.append(order.assign(**label))
    return pd.DataFrame(rows), pd.concat(ranks, ignore_index=True)


def agreement(ranks):
    rows = []
    for key, d in ranks.groupby(["project", "rule", "centered", "omit"]):
        wide = d.pivot(index="name", columns="cap", values="rank")
        if wide.shape != (8, 2) or not np.isfinite(wide).all().all():
            raise ValueError("Incomplete ranking")
        a, b = wide[320], wide[8192]
        rows.append(
            {
                "project": key[0],
                "rule": key[1],
                "centered": key[2],
                "omit": key[3],
                "spearman": spearmanr(a, b).statistic,
                "short_first": a.idxmin(),
                "long_first": b.idxmin(),
                "short_ec": a.loc["EC5026"],
                "long_ec": b.loc["EC5026"],
            }
        )
    return pd.DataFrame(rows)


def base_comparison(data, frame, allele):
    rows = []
    genes = []
    cross = []
    for cap in LENGTHS:
        other = next(k for k in LENGTHS if k != cap)
        for proj, profiles in data[cap].items():
            for profile, runs in profiles.items():
                ref = controls(frame[proj], proj, profile)
                meta = {"cap": cap, "project": proj, "profile": profile}
                cross.append(
                    cross_identify(runs, data[other][proj][profile]).assign(**meta)
                )
                if cap == 320 and proj == "neuron":
                    val, n = scores(allele, ref)
                    genes.append(
                        val.T.reset_index(names="rule").assign(profile=profile, genes=n)
                    )
                for omit in [None, *SEEDS]:
                    avg = mean_response(runs, omit)
                    for centered in [False, True]:
                        x = center(avg) if centered else avg
                        for y in [ref, allele] if proj == "neuron" else [ref]:
                            score, n = scores(x, y)
                            rows.append(
                                score.rename_axis("name")
                                .reset_index()
                                .melt("name", var_name="rule", value_name="cosine")
                                .assign(
                                    **meta,
                                    genes=n,
                                    centered=centered,
                                    omit=omit if omit else 0,
                                )
                            )
    return tuple(pd.concat(x, ignore_index=True) for x in [rows, genes, cross])


def main(args):
    sources, manifest = project_inputs(args.lung, args.bone)
    publish("inputs", manifest, False)
    frame = full_frames(args.lung, args.bone)
    b = book(args.assay, 6)
    try:
        allele = measured(table(b, "Fig4i")).to_frame("allele")
    finally:
        b.close()
    if len(allele) != 16224:
        raise ValueError("Allele records")
    data = {}
    for cap, dest in ((320, HERE), (8192, HERE / "extended")):
        data[cap], stats = decoded(dest, sources, masked(sources, cap))
        publish(("extended/" if cap == 8192 else "") + "draw_stats", stats, False)
    inputs, disease, cross = base_comparison(data, frame, allele)
    assert len(inputs) == 2 * (9 * 4 + 3) * 8 * 4 * 2 and len(cross) == 2 * 9 * 8 * 3
    summary, ranks = summarize(inputs, panel())
    comp = agreement(ranks)
    for kind, df in [
        ("cosines", inputs),
        ("allele", disease),
        ("identities", cross),
        ("ordering", summary),
        ("ranks", ranks),
        ("agreement", comp),
    ]:
        publish("common_" + kind, df, args.write)
    full = summary.loc[~summary.centered & summary.omit.eq(0)]
    print(
        full[
            [
                "cap",
                "project",
                "rule",
                "wins",
                "win_every_profile",
                "auc",
                "ec_rank",
                "ec_min",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(cross.groupby(["cap", "project"]).match.agg(["sum", "size"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for folder in ["lung", "bone", "assay"]:
        p.add_argument(folder, type=Path)
    p.add_argument("--write", action="store_true")
    main(p.parse_args())

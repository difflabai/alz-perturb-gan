"""Do the same first-gene comparisons for the same weights, with batch and precision controls."""

import argparse
import itertools

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import precision_batch as b
    import precision_infer as z
    import second_gene_rank as r
    from precision_batch import tv
require_local(z, b, r)
P = z.P
BRAIN = "brain" in z.TYPES
BONE = "formation" in z.TYPES
POINTS = z.HERE / "notation/order.csv"
MODES = ["original", "single", "fp32"]
FP, FF, BD = "CHEMBL1473", "CHEMBL1676", "CHEMBL1370"
IDS = [BD, FF, FP]
STYLES = ["decimal", "scientific"]
ABC = ["original", "A", "B"]


def inputs():
    src = {
        **b.sources(),
        "batch.json": z.stamp(b.LOCK),
        "precision_eval.py": z.stamp(z.HERE / "precision_eval.py"),
        "second_gene_rank.py": z.stamp(z.HERE / "second_gene_rank.py"),
        "everyday_rank.py": z.stamp(z.HERE / "everyday_rank.py"),
    }
    if BRAIN:
        src["notation/order.csv"] = z.stamp(POINTS)
    return src


def panel(log, x):
    if not BRAIN:
        a = x[
            ["key", "molecule", "name", "version", "form", "source", "mcg", "style"]
        ].copy()
        a["pindex"] = range(1, len(a) + 1)
        if list(log.key) != ["blank", *a.key]:
            raise ValueError("Prompt alignment")
        return a
    ids = z.read(POINTS).query("panel=='daily'").parent.unique()
    base = x.drop_duplicates(["parent", "smiles"]).copy()
    base["key"] = base.parent + "_" + base.version
    base["pindex"] = range(1, len(base) + 1)
    if list(log.key) != ["blank", *base.key]:
        raise ValueError("Prompt alignment")
    a = x[x.parent.isin(ids)].merge(
        base[["parent", "smiles", "key", "pindex"]],
        on=["parent", "smiles"],
        how="left",
        validate="m:1",
    )
    if (
        len(a) != 117
        or a.parent.nunique() != 39
        or a.key.isna().any()
        or not a.groupby("parent").size().eq(3).all()
    ):
        raise ValueError("Expected 39 triplets")
    return (
        a[["key", "parent", "name", "version", "pindex"]]
        .rename(columns={"parent": "molecule"})
        .assign(form="main", source="daily", mcg=0, style=a.version)
    )


def compare(g, w, kind):
    if not len(g):
        raise ValueError("No prompt pairs")
    values = [
        {
            "left": a.key,
            "right": c.key,
            "left_drug": a.molecule,
            "right_drug": c.molecule,
            "section": a.source,
            "form": a.form,
            "kind": kind,
            "left_tokens": a.tokens,
            "right_tokens": c.tokens,
            "gap": abs(a.tokens - c.tokens),
            "distance": tv(w[a.pindex], w[c.pindex]),
            "change": abs(a.score - c.score),
            "sign_flip": a.score * c.score < 0,
        }
        for a, c in g
    ]
    return pd.DataFrame(values)


def between(a):
    # Compare all combinations at one style. Give each drug pair equal weight in each context.
    data = a[a.form == "main"].drop_duplicates("key")
    if BRAIN:
        return [
            (v, w)
            for _, s in data.groupby("style")
            for v, w in itertools.combinations(s.itertuples(), 2)
            if v.molecule != w.molecule
        ]
    return [
        (v, w)
        for _, s in data.groupby(["style", "source"])
        for v, w in itertools.combinations(s.itertuples(), 2)
        if v.molecule != w.molecule
    ]


def within(a):
    return [
        (v, w)
        for _, s in a.groupby(
            ["molecule", "form", "source", "mcg"] + ([] if BRAIN else ["version"])
        )
        for v, w in itertools.combinations(s.drop_duplicates("key").itertuples(), 2)
    ]


def breakdown(a, w, tissue, mode):
    u = compare(within(a), w, "same")
    v = compare(between(a), w, "different")
    cuts = []
    for (source, form), g in u.groupby(["section", "form"], sort=False):
        t = v[v.section == source].copy()
        t["pair"] = [
            "+".join(sorted([a, b]))
            for a, b in zip(t.left_drug, t.right_drug, strict=True)
        ]
        means = t.groupby("pair").distance.mean()
        if len(means) != (741 if BRAIN else 3):
            raise ValueError("Drug coverage")
        denom = means.mean()
        for subset, part in [
            ("all", g),
            ("equal", g[g.gap == 0]),
            ("different", g[g.gap != 0]),
            ("small", g[g.gap.between(1, 3)]),
            ("large", g[g.gap > 3]),
        ]:
            if part.empty:
                continue
            cuts.append(
                {
                    "tissue": tissue,
                    "mode": mode,
                    "source": source,
                    "form": form,
                    "length": subset,
                    "pairs": len(part),
                    "within": part.distance.median(),
                    "between": denom,
                    "ratio": part.distance.median() / denom,
                    "median_score_change": part.change.median(),
                    "sign_flips": part.sign_flip.sum(),
                    "minimum": part.distance.min(),
                    "maximum": part.distance.max(),
                }
            )
    return pd.concat([u, v], ignore_index=True).assign(
        tissue=tissue, mode=mode
    ), pd.DataFrame(cuts)


def lung_choices(df, field, mode):
    out = []
    for fp in [0, 250, 500]:
        trial = df[
            (df.form == "main")
            & (
                (df.source == "fixed")
                if fp == 0
                else ((df.source == "blood") & ((df.molecule != FP) | (df.mcg == fp)))
            )
        ]
        n = 7 if fp else 1
        matrix = np.array(list(itertools.product(range(n), repeat=3)))
        winners = {}
        for k in STYLES:
            vals = (
                trial[trial["style"] == k]
                .pivot(index="version", columns="molecule", values=field)
                .loc[range(n), IDS]
                .to_numpy()
            )
            scores = vals[matrix, np.arange(3)]
            values = scores if BONE else -scores
            order = np.argsort(values, kind="stable")
            sorted_values = np.take_along_axis(values, order, axis=1)
            if (
                not np.isfinite(values).all()
                or (sorted_values[:, 0] == sorted_values[:, 1]).any()
            ):
                raise ValueError("Check ties in inhalers")
            winners[k] = order[:, 0]
        first, second = [winners[s] for s in STYLES]
        out.append(
            dict(
                field=field,
                mode=mode,
                fp_mcg=fp,
                choices=n**3,
                switched=int((first != second).sum()),
                decimal=IDS[first[0]],
                scientific=IDS[second[0]],
                **{
                    s + "_" + key: int((best == i).sum())
                    for s, best in winners.items()
                    for i, key in enumerate(IDS)
                },
            )
        )
    return out


def daily_choices(df, field, mode):
    t = df.pivot(index="molecule", columns="style", values=field).reindex(columns=ABC)
    if t.shape != (39, 3) or t.isna().any().any():
        raise ValueError("Missing daily drug")
    ids = {v: set(t[v].nlargest(4).index) for v in ABC}
    if any(t[v].nlargest(5).iloc[-1] == t[v].nlargest(5).iloc[-2] for v in ABC):
        raise ValueError("Check cutoff")
    return [
        {
            "field": field,
            "mode": mode,
            "left": a,
            "right": b,
            "choices": 4,
            "switched": len(ids[a] - ids[b]),
            "start": "|".join(sorted(ids[a])),
            "end": "|".join(sorted(ids[b])),
        }
        for a, b in itertools.combinations(ABC, 2)
    ]


def evaluate(check):
    records = b.checked()
    log, _, _, _, _, t, x = z.material()
    rows = []
    details = []
    distances = []
    choices = []
    controls = []
    for mode, values in zip(MODES, records, strict=True):
        group = None
        for s in z.TYPES:
            item = log[log.tissue == s].reset_index(drop=True)
            a = panel(item, x)
            positions = a.pindex.to_numpy()
            a["tokens"] = item.tokens.to_numpy()[positions]
            v = values[s].astype(float)
            a["score"] = (-1 if s == "formation" else 1) * r.daily.cosine(
                v[positions] - v[0], t[s]
            )
            allpairs, stat = breakdown(a, v, s, mode)
            distances.append(allpairs)
            details.append(stat)
            if group is None:
                group = a.drop(columns=["score", "tokens"])
            pd.testing.assert_frame_equal(
                group[list(a.drop(columns=["score", "tokens"]))],
                a.drop(columns=["score", "tokens"]),
            )
            group[s] = a.score
            group[s + "_tokens"] = a.tokens
            if mode == "original":
                u = a.drop_duplicates("key")
                for label, base, alter in [
                    ("batch", 0, 1),
                    ("precision", 1, 2),
                    ("both", 0, 2),
                ]:
                    h = tv(records[base][s], records[alter][s])
                    r0 = h[u.pindex]
                    controls.append(
                        {
                            "tissue": s,
                            "change": label,
                            "prompts": len(u),
                            "blank": h[0],
                            "affected": (r0 > 0).sum(),
                            "median": np.median(r0),
                            "maximum": r0.max(),
                            "minimum": r0.min(),
                        }
                    )
        group["score"] = group[list(z.TYPES)].mean(axis=1)
        rows.append(group.assign(mode=mode))
        for field in [*z.TYPES, "score"] if BONE else ["score"]:
            choices.extend(
                (daily_choices if BRAIN else lung_choices)(group, field, mode)
            )
    tables = {
        "distances": pd.concat(distances, ignore_index=True),
        "summary": pd.concat(details, ignore_index=True),
        "scores": pd.concat(rows, ignore_index=True),
        "choices": pd.DataFrame(choices),
        "controls": pd.DataFrame(controls),
    }
    for k, v in tables.items():
        z.publish(P / (k + ".csv"), v, check)
    z.publish(
        P / "evaluation.json",
        {"source": inputs(), "tables": {k: z.stamp(P / (k + ".csv")) for k in tables}},
        check,
    )
    print(
        tables["summary"]
        .query("length=='all' and form=='main'")[
            ["tissue", "mode", "source", "within", "between", "ratio", "sign_flips"]
        ]
        .to_string(index=False)
    )
    print(
        tables["choices"]
        .query("field=='score'")[["mode", "choices", "switched"]]
        .to_string(index=False)
    )
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    evaluate(cli.parse_args().check)

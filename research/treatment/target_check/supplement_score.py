"""Recheck separately frozen diagnostics, including every corresponding control."""

import argparse

import numpy as np
import pandas as pd

from common import HERE, STUDY, dump, load, read, sha
from panel import FRESH, FULL, OMIT, PRIMARY, REPEAT, SUB
from score_links import bags, band, error, inputs, result


def verified():
    t, pred, ranks = inputs()
    lock = load("extra_lock.json")
    if lock["study"] != STUDY or lock["failed"]:
        raise ValueError("missing diagnostic")
    for file, value in lock["files"].items():
        if sha(HERE / file) != value:
            raise ValueError(file)
    frame = read("supplement.csv")
    if not frame[["key", "family", "name"]].equals(t[["key", "family", "name"]]):
        raise ValueError("diagnostic roster")
    extra = load("supplement_orders.json")
    if set(extra) & set(ranks) or set(extra) != set(frame.columns[3:]):
        raise ValueError("labels")
    for name, order in extra.items():
        if (
            list(t.key.iloc[np.argsort(-frame[name].to_numpy(), kind="stable")])
            != order
        ):
            raise ValueError(name)
    return t, pd.concat([pred, frame.iloc[:, 3:]], axis=1), {**ranks, **extra}


def locate(keys, base, suffix):
    options = [
        name
        for name in keys
        if name.removeprefix("Supplement ")
        in (base + suffix, base + " retry" + suffix, base + suffix + " retry")
    ]
    if len(options) != 1:
        raise ValueError((base, suffix, options))
    return options[0]


def run(check):
    t, fits, ranks = verified()
    original = load("picks.json")
    extra = load("supplement_picks.json")
    results = []
    contrasts = []
    for g, idx in [
        ("all", t.key.notna()),
        ("with proxy", t.proxy),
        ("unseen targets", t.unseen),
    ]:
        if idx.sum() < 10:
            if g in original or g in extra:
                raise ValueError("small subset")
            continue
        d = t[idx]
        y = d["all"].to_numpy()
        fits_here = fits[idx]
        draws = bags(d.family)
        use = set(d.key)
        picks = {**original[g], **extra[g]}
        if set(picks) != set(ranks):
            raise ValueError("missing methods")
        scores = {}
        for name, order in ranks.items():
            keys = [k for k in order if k in use][:10]
            if keys != picks[name]:
                raise ValueError(name)
            r = result(g, d, keys, name)
            if name in fits:
                r.update(error(fits_here[name].to_numpy(), y))
            scores[name] = r
            if name.startswith("Supplement "):
                results.append(r)
        best = max(
            (m for m in scores if m.startswith("Original ")),
            key=lambda m: scores[m]["repeats"],
        )
        for seed, suffix in REPEAT.items():
            method = locate(scores, PRIMARY, suffix)
            refs = [
                locate(scores, FRESH, suffix),
                method.replace(PRIMARY, SUB),
                method.replace(PRIMARY, OMIT),
                FULL,
                best,
            ]
            for b in refs:
                u = d.key.isin(picks[method])
                v = d.key.isin(picks[b])
                diff, lo, hi = band(
                    (u.astype(int) - v.astype(int)) * d.repeat, draws, False
                )
                record = {
                    "group": g,
                    "seed": seed,
                    "method": method,
                    "reference": b,
                    "diagnostic": method in extra[g] or b in extra[g],
                    "overlap": int((u & v).sum()),
                    "hits": scores[method]["repeats"],
                    "reference_hits": scores[b]["repeats"],
                    "clear": scores[method]["clear"],
                    "reference_clear": scores[b]["clear"],
                    "difference": int(diff),
                    "lower": lo,
                    "upper": hi,
                    "added": "|".join(d.name[u & ~v]),
                    "lost": "|".join(d.name[v & ~u]),
                    "gained_repeats": "|".join(d.name[u & ~v & d.repeat.eq(1)]),
                    "missed_repeats": "|".join(d.name[v & ~u & d.repeat.eq(1)]),
                }
                if b in fits:
                    dv, l, h = band(
                        (fits_here[b] - y) ** 2 - (fits_here[method] - y) ** 2,
                        draws,
                        True,
                    )
                    record.update(error_reduction=dv, error_low=l, error_high=h)
                contrasts.append(record)
    dump(
        "supplement_performance.csv",
        pd.DataFrame(results, columns=read("performance.csv").columns),
        check,
    )
    cmp = pd.DataFrame(contrasts)
    dump("completed.csv", cmp, check)
    print(STUDY, len(results), len(cmp))
    print(
        cmp.loc[
            cmp.group.eq("all") & cmp.reference.str.contains(FRESH),
            ["seed", "hits", "reference_hits", "overlap", "lower", "upper"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)

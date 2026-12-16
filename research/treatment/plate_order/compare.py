"""Evaluate the locked lists and pair order with family reweighting."""

import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from matched import (
    ARCHIVE,
    HERE,
    LOW,
    NEW,
    TENS,
    UNIT,
    common,
    e,
    inventory,
    level_weights,
    load_plates,
    margins,
    order,
    read,
    round_dir,
    save,
    source,
)

from models import holm, permutation  # isort: skip

BASE = "Other cells"
RIDGE = "Ridge for pairs"
N = 2000
RECHECK = "First plate"
ORACLE = "Maximum with both readings"


def series(p):
    return re.split(r"[0-9_.]", p, maxsplit=1)[0]


def join_panel(task, layout, plates):
    path = "lower.csv.gz" if task == LOW else "high.csv.gz"
    pred = read(HERE / path)
    pred["level"] = pred.level.astype(float)
    pref = "history" if task == ARCHIVE else "listed"
    pred = pred[pred.role == pref].reset_index(drop=True)
    choices = json.loads((round_dir(task) / "picks.json").read_text())
    cols = list(choices)
    if cols != list(pred.columns[7:]):
        if set(cols) != set(pred.columns[7:]):
            raise ValueError("Changed scores")
        cols = list(pred.columns[7:])
    tr = pred.drop_duplicates("key", keep="last")
    ranks = tr.set_index("key").to_dict("index")
    if choices != e.pick(ranks, cols, ranks):
        raise ValueError("Unfrozen order")
    src = "wider_plates" if task == ARCHIVE else "individual_wells"
    levels = read(
        src + "/levels.csv.gz",
        [
            "key",
            "pert_dose",
            "growth",
            "anchor",
            "first",
            "later_direct",
            "plates",
        ],
    ).rename(columns={"pert_dose": "level"})
    z = pred.merge(levels, on=UNIT + ["plates"], how="left", validate="1:1")
    if (
        z.growth.isna().any()
        or not z.growth.isin(["unknown", "clear", "warning"]).all()
    ):
        raise ValueError("Growth status")
    seen = read("individual_wells/cutoffs.csv").set_index("view")
    cut = float(seen.loc["direct", "cutoff"])
    z["later_direct"] = z.later_direct.astype(float)
    z["cut"] = cut
    z["hit"] = (z["first"] > cut) & (z.later_direct > cut)
    if task == ARCHIVE:
        ref = read("wider_plates/historical.csv").set_index("id")
        if set(z.key) != set(ref[ref.outcome != "unknown"].index) or not np.array_equal(
            z.hit.to_numpy(), ref.loc[z.key].outcome.eq("pass").to_numpy()
        ):
            raise ValueError("Archive")
        # History has no common current.csv peak. Do not label it out of range.
        z["covered"] = None
    elif task == TENS:
        ref = read("shared_tests/tests.csv")
        ref = ref[ref.scope == task].set_index("key")
        if set(z.key) != set(ref.index) or not np.array_equal(
            z.hit.to_numpy(), ref.loc[z.key]["pass"].astype(bool)
        ):
            raise ValueError("Listed")
    by = layout.merge(z[UNIT], on=UNIT, validate="m:1")
    pos = {
        (r.key, r.level, r.rna_plate): frozenset(str(r.rna_well).split("|"))
        for r in by.itertuples()
    }
    ids = defaultdict(list)
    for k, d, p in pos:
        ids[k, d].append(p)
    ordered = [
        sorted(ids[k, l], key=order)
        for k, l in z[UNIT].itertuples(index=False, name=None)
    ]
    z["first_plate"] = [p[0] for p in ordered]
    z["other_plates"] = ["|".join(p[1:]) for p in ordered]
    if not np.array_equal(z.plates, [len(p) for p in ordered]):
        raise ValueError("Technical replicates")
    if any(plates[r.key, r.level, r.first_plate] != r.first for r in z.itertuples()):
        raise ValueError("First")
    return z, choices, cols, pos


def reweight(t, ix, w, performance, n=N):
    families, code = np.unique(t.cluster, return_inverse=True)
    groups = code[ix]
    if (groups[:, 0] == groups[:, 1]).any():
        raise ValueError("Family inside pair")
    rng = np.random.default_rng(16122026)
    out = []
    for offset in range(0, n, 64):
        f = rng.exponential(size=(min(n - offset, 64), len(families)))
        z = f[:, groups[:, 0]] * f[:, groups[:, 1]] * w[None, :]
        out.append((z @ performance) / z.sum(axis=1, keepdims=True))
    return np.concatenate(out)


def main_rules(cols):
    return [
        m + suffix
        for m in NEW
        for suffix in ("", " reversed", " draw order")
        if m + suffix in cols
    ]


def generate(t, ix, names, plates, pos):
    y = margins(t, ix, names, plates)
    ids = t.key.to_numpy()
    levels = t.level.to_numpy()
    cover = t.covered.to_numpy()
    health = t.growth.to_numpy()
    rows = []
    for (a, b), p, (one, later) in zip(ix, names, y, strict=True):
        k, l = ids[a], ids[b]
        d = levels[a]
        if d != levels[b]:
            raise ValueError("Wrong dose")

        def changed(x, d=d, p=p):
            first = pos[x, d, p[0]]
            return all(not first.intersection(pos[x, d, j]) for j in p[1:])

        lab = sorted({series(x) for x in p})
        rows.append(
            {
                "left": k,
                "right": l,
                "level": d,
                "first": p[0],
                "others": "|".join(p[1:]),
                "one": one,
                "later": later,
                "growth": health[a] == health[b] == "clear",
                "blood": bool(cover[a] and cover[b]) if cover[a] is not None else None,
                "moved": changed(k) and changed(l),
                "series": "|".join(lab),
                "mixed": len(lab) > 1,
            }
        )
    return pd.DataFrame(rows)


def accuracy(scores, ix, outcomes):
    d = np.sign(scores[ix[:, 0]] - scores[ix[:, 1]])
    y = np.sign(outcomes)
    agreement = 0.5 + 0.5 * np.mean(y, axis=1)
    one = 0.5 + 0.5 * y[:, 0] * y[:, 1]
    maximum = 0.5 + np.abs(agreement - 0.5)
    return np.column_stack([0.5 + d * (agreement - 0.5)[:, None], one, maximum])


def summarize(t, tx, idx, pairs, cols, task, subset, output):
    selected = np.flatnonzero(np.asarray(idx))
    sub = pairs.iloc[selected]
    if sub.empty:
        output["panels"].append(
            {
                "task": task,
                "scope": subset,
                "drugs": 0,
                "families": 0,
                "matched_levels": 0,
                "pairs": 0,
                "plates": 0,
            }
        )
        return
    ix, w = level_weights(t, tx[selected])
    nodes = t.iloc[np.unique(ix)]
    results = accuracy(
        t[cols].to_numpy(float), ix, sub[["one", "later"]].to_numpy(float)
    )
    weight = w.sum(axis=1)
    a = weight @ results
    endpoints = [*cols, RECHECK, ORACLE]
    all_plates = set(sub["first"])
    for s in sub.others:
        all_plates.update(s.split("|"))
    report = {
        "task": task,
        "scope": subset,
        "drugs": nodes.key.nunique(),
        "families": nodes.cluster.nunique(),
        "matched_levels": len(nodes),
        "pairs": len(sub),
        "plates": len(all_plates),
        "first_agrees": a[-2],
        "ceiling": a[-1],
    }
    output["panels"].append(report)
    # One set of paired reweightings across all methods for this comparison.
    if subset in {
        "all",
        "in range",
        "clear growth",
        "in range and clear",
        "changed position",
        "multiple series",
    }:
        reps = reweight(t, ix, weight, results)
        lo, hi = np.quantile(reps, [0.025, 0.975], axis=0)
        for j, name in enumerate(endpoints):
            output["orders"].append(
                {
                    **report,
                    "method": name,
                    "agreement": a[j],
                    "low": lo[j],
                    "high": hi[j],
                }
            )
        for model in main_rules(cols):
            j = endpoints.index(model)
            for k, name in enumerate(endpoints):
                if model == name:
                    continue
                x, y = np.quantile(reps[:, j] - reps[:, k], [0.025, 0.975])
                output["paired"].append(
                    {
                        "task": task,
                        "scope": subset,
                        "model": model,
                        "comparator": name,
                        "difference": a[j] - a[k],
                        "low": x,
                        "high": y,
                    }
                )
    else:
        for j, name in enumerate(endpoints):
            output["omissions"].append({**report, "method": name, "agreement": a[j]})
    if subset == "all":
        report_per_drug(t, ix, w, results, endpoints, output, task)


def report_per_drug(t, ix, w, results, endpoints, output, task):
    sel = [RECHECK, ORACLE, BASE, RIDGE, *main_rules(endpoints)]
    m = results[:, [endpoints.index(k) for k in sel]]
    ix_key = t.key.to_numpy()[ix]
    part = []
    for side in (0, 1):
        x = pd.DataFrame(m * w[:, [side]], columns=sel)
        x["key"] = ix_key[:, side]
        x["other"] = ix_key[:, 1 - side]
        x["mass"] = w[:, side]
        part.append(x)
    both = pd.concat(part)
    for k, group in both.groupby("key"):
        row = {
            "task": task,
            "key": k,
            "partners": group.other.nunique(),
            "pairs": len(group),
        }
        for c in sel:
            row[c] = group[c].sum() / group.mass.sum()
        output["per_drug"].append(row)


def single(task, t, choices, cols, output, check):
    u = t.drop_duplicates("key", keep="last").copy()
    u["mean_score"] = (u["first"] + u.later_direct) / 2
    y = u.set_index("key").hit.astype(int).to_dict()
    f = u.set_index("key").cluster.to_dict()
    old = choices["ParticleGAN"]

    def rho(a, b):
        x = a.rank().to_numpy()
        z = b.rank().to_numpy()
        return np.corrcoef(x, z)[0, 1] if np.ptp(x) and np.ptp(z) else None

    for name in cols:
        q = choices[name]
        active = u.set_index("key").loc[q]
        hit = active[active.hit]
        s = {
            "task": task,
            "method": name,
            "tested": len(u),
            "families": len(set(f.values())),
            "all_hits": int(u.hit.sum()),
            "uniform": 10 * u.hit.mean(),
            "hit": len(hit),
            "unknown": 0,
            "an_old_pick": len(set(q) & set(old)),
            "overlap_other": len(set(q) & set(choices[BASE])),
            "clear": len(hit[hit.growth == "clear"]),
            "warning": len(hit[hit.growth == "warning"]),
            "unknown_growth": len(hit[hit.growth == "unknown"]),
            "under_peak": None if task == ARCHIVE else int(hit.covered.sum()),
            "clear_under_peak": None
            if task == ARCHIVE
            else int((hit.covered & hit.growth.eq("clear")).sum()),
            "first_and_rest": rho(u["first"], u.later_direct),
            "first": rho(u[name], u["first"]),
            "others": rho(u[name], u["later_direct"]),
            "both": rho(u[name], u.mean_score),
            "names": "|".join(hit.name),
        }
        output["yield"].append(s)
        if name in main_rules(cols):
            for other, v in choices.items():
                if other == name:
                    continue
                n, p = permutation(q, v, y, f)
                output["contrasts"].append(
                    {
                        "task": task,
                        "method": name,
                        "comparator": other,
                        "overlap": len(set(q) & set(v)),
                        "difference": len(hit) - sum(y[k] for k in v),
                        "families": n,
                        "raw": p,
                    }
                )
    u["task"] = task
    output["selected"].extend(
        u[
            [
                "task",
                "key",
                "name",
                "cluster",
                "level",
                "covered",
                "growth",
                "plates",
                "first_plate",
                "anchor",
                "other_plates",
                "first",
                "later_direct",
                "cut",
                "hit",
            ]
        ].to_dict("records")
    )
    e.save(
        round_dir(task) / "outcomes.csv",
        [{"id": k, "outcome": "pass" if y[k] else "fail"} for k in sorted(y)],
        check,
    )


def run(check):
    _, layout = inventory(source())
    plates = load_plates(False)
    output = defaultdict(list)
    all_pairs = []
    for task in (TENS, LOW, ARCHIVE):
        t, choices, cols, pos = join_panel(task, layout, plates)
        single(task, t, choices, cols, output, check)
        for r in t.itertuples():
            output["levels"].append(
                {
                    "task": task,
                    "key": r.key,
                    "name": r.name,
                    "level": r.level,
                    "covered": r.covered,
                    "growth": r.growth,
                    "growth_level": r.anchor,
                    "first": r.first,
                    "others": r.later_direct,
                    "hit": r.hit,
                    "threshold": r.cut,
                    "plates": r.plates,
                }
            )
        shared = common(t.assign(fold=-1), layout)
        ix, mass = level_weights(t, list(shared))
        pairs = generate(t, ix, shared.values(), plates, pos)
        pairs["mass"] = mass.sum(axis=1)
        pairs["task"] = task
        all_pairs.append(pairs)
        filters = {
            "all": np.ones(len(pairs), dtype=bool),
            "clear growth": pairs.growth,
            "changed position": pairs.moved,
            "multiple series": pairs.mixed,
        }
        if task != ARCHIVE:
            filters["in range"] = pairs.blood
            filters["in range and clear"] = pairs.blood & pairs.growth
        families = pairs.series.str.split("|", regex=False).map(set)
        for code in sorted(set.union(*families)):
            filters["omit " + code] = families.map(lambda x, code=code: code not in x)
        for label, subset in filters.items():
            summarize(t, ix, subset, pairs, cols, task, label, output)
        print(e.STUDY, task, len(pairs), len(choices), flush=True)
    for section in ((TENS, LOW), (ARCHIVE,)):
        rows = [x for x in output["contrasts"] if x["task"] in section]
        for x, p in zip(rows, holm([z["raw"] for z in rows]), strict=True):
            x["adjusted"] = p
    for name, items in output.items():
        t = pd.DataFrame(items)
        if name != "selected":
            for k in t.select_dtypes(include="float").columns:
                t[k] = t[k].map(lambda x: "" if pd.isna(x) else format(x, ".11g"))
        save(name + ".csv", t, check)
    save("pairs.csv.gz", pd.concat(all_pairs, ignore_index=True), check)


if __name__ == "__main__":
    run(e.checkarg())

"""Match each drug group to solvent wells on the exact same plates."""

import argparse
import itertools

import numpy as np
import pandas as pd

from sources import GROUP, ID, LABEL, STUDY, UNIT, WELL, dump, read, verify_source

BASIC = ["single", "repeat", "agreement", "mean_score"]
LINES = ["Main", "At least ten", "Edge class", "Row", "Column", "Pairwise"]


def load():
    verify_source()
    ctl = read("../individual_wells/solvent_wells.csv.gz")
    ids = read("solvent_labels.csv.gz")
    v = ctl.merge(ids[ids.accepted > 0], on=WELL, validate="1:1")
    assert len(v) == len(ctl) == ids.accepted.gt(0).sum()
    assert v.groupby("rna_plate").direct.transform("size").eq(v.plate_size).all()
    p = read(
        "../equal_repeats/plates.csv.gz",
        usecols=[
            *ID,
            "wells",
            "detections",
            "project",
            "direct",
            "separate",
            "controls",
            "rank",
        ],
    )
    l = read(
        "../equal_repeats/levels.csv.gz",
        usecols=[
            *UNIT,
            "name",
            "within",
            "result",
            "growth",
            "plates",
            "positive",
            "free_peak_min_uM",
        ],
    )
    m = read("../growth_transfer/families.csv", usecols=["key", "family"])
    info = read(
        "../repeat_pattern/cell_labels.csv",
        usecols=["rna_plate", LABEL, "project_code"],
    )
    x = read(
        "../quality/wells.csv.gz",
        usecols=[*ID, "rna_well", "qc_pass", "pert_id", "sample_id"],
    )
    x = x[x.qc_pass.eq(1)]
    w = x.drop_duplicates([*ID, "rna_well", "pert_id"])
    assert not w.duplicated(WELL).any() and w.merge(v, on=WELL).empty
    sizes = (
        w.groupby(ID)
        .size()
        .rename("unique_wells")
        .to_frame()
        .join(x.groupby(ID).size().rename("det"))
    )
    q = p.merge(sizes, on=ID, validate="1:1")
    assert (
        len(q) == len(p)
        and q.unique_wells.eq(q.wells).all()
        and q.det.eq(q.detections).all()
    )
    q = (
        q.merge(info, on="rna_plate", validate="m:1")
        .merge(m, on="key", validate="m:1")
        .merge(l, on=UNIT, validate="m:1")
    )
    sel = read(
        "../equal_repeats/testing.csv",
        usecols=["key", "high_uM", "low_uM"],
        na_values=[""],
    )
    q = q.merge(sel, on="key", validate="m:1")
    q["selection"] = np.select(
        [q.pert_dose == q.high_uM, q.pert_dose == q.low_uM],
        ["higher", "lower"],
        "other",
    )
    q = q.merge(
        w[~w.duplicated(ID, keep=False)][[*ID, "rna_well", "pert_id"]],
        on=ID,
        how="left",
        validate="1:1",
    )
    for label, col in [("higher", "high_uM"), ("lower", "low_uM")]:
        assert set(q.loc[q.selection.eq(label), "key"]) == set(
            sel.loc[sel[col].notna(), "key"]
        )
    assert len(q) == len(p) and q.rna_well.isna().eq(q.wells.gt(1)).all()
    assert q.project.eq(q.project_code).all()
    assert q.rna_plate.map(v.groupby("rna_plate").size()).fillna(0).eq(q.controls).all()
    assert q.groupby(UNIT).key.transform("size").eq(q.plates).all()
    cuts = (
        read("../individual_wells/cutoffs.csv").set_index("view").cutoff.astype(float)
    )
    for df in [v, q]:
        df["hit"] = df.direct.gt(cuts.direct)
        df["agree"] = df.hit & df.separate.gt(cuts.separate)
    assert q.groupby(UNIT).hit.transform("sum").eq(q.positive).all()
    return q.sort_values(ID, ignore_index=True), v.sort_values(WELL, ignore_index=True)


def at_edge(t):
    if len(t) != 3 or t[0] not in "ABCDEFGHIJKLMNOP" or not 1 <= int(t[1:]) <= 24:
        raise ValueError(t)
    return t[0] in "AP" or int(t[1:]) in (1, 24)


def pairs(count, n):
    if n < 2:
        raise ValueError("single")
    return count * (count - 1) / (n * (n - 1))


def fresh(z):
    # Probability of two positives under independent position draws across plates.
    m = z.mean(axis=1)
    return (m.sum() ** 2 - (m * m).sum()) / (len(m) * (len(m) - 1))


def positions(v):
    d = {}
    for x in v.itertuples():
        d.setdefault(x.rna_plate, {})[x.rna_well] = (x.direct, x.hit, x.agree)
    return d


def describe(drugset, controlset, meta):
    # axes for controls are plate, common well, (score, hit, agreement)
    n, s, _ = controlset.shape
    assert n == len(drugset) and n >= 2 and s >= 4
    a, b = drugset[:, 1:].sum(axis=0)
    m = controlset[:, :, 1:].sum(axis=0)
    h, w = m.T
    second = np.partition(drugset[:, 0], -2)[-2]
    second_ctl = np.partition(controlset[:, :, 0], -2, axis=0)[-2]
    info = {
        **meta,
        "n": n,
        "shared": s,
        "hits": int(a),
        "agree": int(b),
        "controls_with_two": int((h >= 2).sum()),
        "controls_with_both_scores_twice": int((w >= 2).sum()),
        "controls_as_many": int((h >= a).sum()),
        "second_score": second,
        "controls_as_high": int((second_ctl >= second).sum()),
        "control_second_median": np.median(second_ctl),
        "top_control_second": second_ctl.max(),
        "single": a / n,
        "repeat": pairs(a, n),
        "agreement": pairs(b, n),
        "mean_score": drugset[:, 0].mean(),
        "single_control": h.mean() / n,
        "repeat_control": pairs(h, n).mean(),
        "agreement_control": pairs(w, n).mean(),
        "mean_score_control": controlset[:, :, 0].mean(),
        "independent": max(0, fresh(controlset[:, :, 1])),
    }
    for field in BASIC:
        info[field + "_diff"] = info[field] - info[field + "_control"]
    return info


def single_readings(t, dct):
    rows = []
    for x in t[t.within & t.hit].itertuples():
        sols = dct.get(x.rna_plate, {})
        c = np.array(list(sols.values())).reshape(-1, 3)
        rows.append(
            {
                "key": x.key,
                "name": x.name,
                "level": x.pert_dose,
                "selection": x.selection,
                "plate": x.rna_plate,
                "well": x.rna_well,
                "label": x.cell_mfc_name,
                "direct": x.direct,
                "separate": x.separate,
                "agree": x.agree,
                "wells": x.wells,
                "controls": len(sols),
                "solvent_hits": int(c[:, 1].sum()) if len(c) else None,
                "at_least_as_high": int((c[:, 0] >= x.direct).sum())
                if len(c)
                else None,
                "rank": 1 + int((c[:, 0] >= x.direct).sum()) if len(c) else None,
                "highest_control": c[:, 0].max() if len(c) else None,
                "other_plates": x.plates - 1,
                "result": x.result,
                "growth": x.growth,
            }
        )
    return pd.DataFrame(rows)


def groups(t, dct):
    eligible = t.wells.eq(1) & t.controls.ge(4)
    a = t.loc[eligible].copy()
    roster = t[
        [
            *ID,
            "name",
            "wells",
            "detections",
            "controls",
            "within",
            "rna_well",
            "pert_id",
            LABEL,
            "selection",
            "hit",
            "agree",
        ]
    ].copy()
    roster["reason"] = np.where(
        t.wells.ne(1), "Several wells", "Fewer than four controls"
    )
    roster["group"] = None
    roster["available"] = 0
    roster["shared"] = None
    out = []
    for i, (identity, z) in enumerate(a.groupby(GROUP), 1):
        row = z.iloc[0]
        facts = dict(zip(GROUP, identity, strict=True))
        facts.update(
            group=i,
            name=row["name"],
            family=row.family,
            growth=row.growth,
            within=row.within,
            selection=row.selection,
            result=row.result,
        )
        drugset = z[["direct", "hit", "agree"]].to_numpy(float)
        plates = list(z.rna_plate)
        common = sorted(set.intersection(*(set(dct[p]) for p in plates)))
        reason = (
            "Included"
            if len(plates) >= 2 and len(common) >= 4
            else (
                "Single plate"
                if len(plates) == 1
                else "Fewer than four shared positions"
            )
        )
        roster.loc[z.index, ["reason", "group", "available", "shared"]] = [
            reason,
            i,
            len(plates),
            len(common),
        ]
        if len(plates) < 2:
            continue

        def emit(line, idx, wells, plates=plates, facts=facts, drugset=drugset):
            if len(wells) < 4:
                return
            chosen = [plates[k] for k in idx]
            matrix = np.asarray([[dct[p][u] for u in wells] for p in chosen], float)
            attrib = dict(
                **facts, mode=line, plates="|".join(chosen), locations="|".join(wells)
            )
            out.append(describe(drugset[idx], matrix, attrib))

        if len(common) >= 4:
            ids = list(range(len(plates)))
            w = row.rna_well
            emit("Main", ids, common)
            if len(common) >= 10:
                emit("At least ten", ids, common)
            emit("Edge class", ids, [u for u in common if at_edge(w) == at_edge(u)])
            emit("Row", ids, [u for u in common if w[0] == u[0]])
            emit("Column", ids, [u for u in common if w[1:] == u[1:]])
        for j, k in itertools.combinations(range(len(plates)), 2):
            positions = sorted(set(dct[plates[j]]) & set(dct[plates[k]]))
            emit("Pairwise", [j, k], positions)
    g = pd.DataFrame(out)
    assert roster.reason.eq("Included").sum() == g.loc[g["mode"] == "Main", "n"].sum()
    return g, roster


def selected(t, main):
    z = t[t.selection != "other"]
    out = []
    for (k, name), f in z.groupby(["key", "name"]):
        if f.selection.nunique() != 2:
            continue
        raw = set(f[f.selection == "higher"][LABEL]) & set(
            f[f.selection == "lower"][LABEL]
        )
        data = main[(main.key == k) & main.selection.ne("other")]

        def common(df):
            return sorted(
                set(df[df.selection == "higher"][LABEL])
                & set(df[df.selection == "lower"][LABEL])
            )

        eligible = common(data)
        hit = common(data[data.hits >= 2])
        agreement = common(data[data.agree >= 2])
        clear = common(data[(data.hits >= 2) & data.growth.eq("clear")])
        strict = common(data[(data.agree >= 2) & data.growth.eq("clear")])
        out.append(
            {
                "key": k,
                "name": name,
                "lower": f.loc[f.selection == "lower", "pert_dose"].iloc[0],
                "higher": f.loc[f.selection == "higher", "pert_dose"].iloc[0],
                "same_label": bool(raw),
                "matched": bool(eligible),
                "repeated": bool(hit),
                "agreed": bool(agreement),
                "growth_clear": bool(clear),
                "agreed_and_clear": bool(strict),
                "matched_labels": "|".join(eligible),
                "positive_labels": "|".join(hit),
                "result": f.result.iloc[0],
            }
        )
    return pd.DataFrame(out)


def run(check):
    t, v = load()
    dct = positions(v)
    g, roster = groups(t, dct)
    main = g[g["mode"] == "Main"]
    positives = single_readings(t, dct)
    both = selected(t, main)
    for name, df in [
        ("groups.csv.gz", g),
        ("included.csv.gz", roster),
        ("single.csv", positives),
        ("selected.csv", both),
        ("within.csv", main[main.within].drop(columns=["mode", "locations"])),
    ]:
        dump(name, df, check)
    print(
        STUDY,
        len(main),
        len(positives),
        both[["matched", "repeated", "agreed_and_clear"]].sum().to_dict(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)

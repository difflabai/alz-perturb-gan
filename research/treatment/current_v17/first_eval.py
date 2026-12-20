"""Score the fixed family-held predictions. The later screens are selected, not fresh panels."""

import argparse
import json

import numpy as np
import pandas as pd

import family_metrics as fm
import first_fit as f
from first_fit import PG, ROUND, D, P, s, save, stamp

B = 10000
SEED = 261220
SOURCE = s.WIDE / "outcomes.csv"
PRACTICAL = [f.HEAD[0], f.HEAD[3]]
SEARCH = [f.BASE, f.RANDOM, f.LOCAL]


def panel(t, a):
    u = s.table(SOURCE).set_index("key", verify_integrity=True).loc[t.key].reset_index()
    for col in ["key", "name", "family"]:
        np.testing.assert_array_equal(u[col], t[col])
    x = a.copy()
    for col in [
        "listed",
        "exposure",
        "free_peak_min_uM",
        "free_peak_max_uM",
        "screen_um",
        "status",
    ]:
        x[col] = u[col]
    x["within"] = x.exposure.eq("within lower estimate")
    if D == "alz":
        import first_neuron as nb

        meta = json.loads((P / "source.json").read_text())
        if (
            stamp(P / "lock.json") != meta["inputs"]
            or stamp(P / "confirmation.csv") != meta["confirmation"]
            or stamp(P / "neuron.csv") != meta["neurons"]
            or meta["table"] != nb.S3_SHA256
            or stamp(nb.RESULT / "confirmation_subset.csv") != meta["existing"]
            or stamp(nb.RESULT / "neurite_overlap.csv") != meta["survey"]
        ):
            raise ValueError("Changed source")
        c = s.table(P / "confirmation.csv")
        nb.verify(c, t)
        out = s.table(P / "neuron.csv")
        pd.testing.assert_frame_equal(
            out, nb.damaged(t).reset_index(), check_exact=True
        )
        x = x.merge(
            c[["key", *nb.COLS, "confirmation_repeat_positive"]],
            on="key",
            how="left",
            validate="1:1",
        )
        x = x.merge(out, on="key", how="left", validate="1:1")
    if D == "copd":
        x["repurchase"] = u.repurchase_increased_growth
        x["larger"] = u.increased_bronchosphere_area
        x["formation"] = u.increased_colony_formation
        if (
            x.repurchase.count() != 9
            or x.larger.count() != 4
            or x.larger[x.repurchase.ne(True)].notna().any()
        ):
            raise ValueError("Changed repurchase panel")
    if D == "osteo":
        x["alp"] = u.alp
        x["alp_high"] = u.alp_high
        if x.alp.isna().ne(x.alp_high.isna()).any() or (x.alp > x.alp_high).any():
            raise ValueError("ALP mismatch")
        x["formation_warning"] = x.alp_high.le(0.70).where(x.alp_high.notna())
    if not np.array_equal(x.key, t.key):
        raise ValueError("Misaligned lab results")
    return x


def endpoints(data, rev):
    a, anchor, _, _, y, truth = f.r.views(data, rev)
    x = data.assign(
        early=a,
        late=y,
        anchor=anchor,
        hit=truth,
        both=truth & anchor,
        new=truth & ~anchor,
    )
    x["lower_exposure_hit"] = truth & x.within
    x["within_both"] = x.both & x.within
    flags = ["anchor", "both", "new", "within", "lower_exposure_hit", "within_both"]
    if D == "alz":
        x["low_energy"] = x["viability1" if rev else "viability2"] < -1
        x["listed_damage"] = x.damage.eq(True)
        x["damage_unknown"] = x.damage.isna()
        x["repeated_damage"] = x.both & x.listed_damage
        flags.extend(
            ["low_energy", "listed_damage", "damage_unknown", "repeated_damage"]
        )
    if D == "copd":
        x["low_growth"] = y < -1.96
        x["early_low_growth"] = a < -1.96
        x["new_low"] = x.low_growth & ~x.early_low_growth
        flags.extend(["low_growth", "new_low"])
    if D == "osteo":
        x["missing_alp"] = x.alp.isna()
        x["low_alp"] = x.formation_warning.eq(True)
        x["new_low_alp"] = x.new & x.low_alp
        flags.extend(["missing_alp", "low_alp", "new_low_alp"])
    if x[flags].isna().any().any() or not np.isfinite(x[["early", "late"]]).all().all():
        raise ValueError("Invalid measures")
    return x, flags


def compare(t, v, top, rev, frac, draws=B, opposite=False):
    x, flags = endpoints(t, rev)
    measures = f.rules(v)
    scores = v[measures].to_numpy()
    if not np.array_equal(x.key, v.key) or not np.array_equal(x.fold, v.fold):
        raise ValueError("Changed score order")
    if opposite:
        if D != "copd":
            raise ValueError("Only for the growth panel")
        x = x.assign(
            hit=x.low_growth,
            late=-x.late,
            anchor=x.early_low_growth,
            both=x.early_low_growth & x.low_growth,
            new=x.new_low,
            lower_exposure_hit=x.within & x.low_growth,
            within_both=x.within & x.low_growth & x.early_low_growth,
        )
        scores = -scores
    y = x.hit.to_numpy(bool)
    group, a, selected, stats = fm.fixed(x, scores, x.late.to_numpy(), y, measures)
    if not opposite:
        fm.check_selected(x, measures, selected, top)
    j = measures.index(PG)
    table = a.assign(**{k: x[k].to_numpy()[selected].sum(0) for k in flags})
    ranges = fm.uncertainty(x, y, stats, j, "family", True, draws, SEED)
    b = pd.concat([table, ranges], axis=1)
    z = b.set_index("rule")
    b["additional"] = z.at[PG, "hits"] - b.hits
    b["gain"] = z.at[PG, "correct"] - b.correct
    b["seeds_better"] = b.hits < z.loc[f.SEEDS, "hits"].min()
    b["gain_rule"] = (b.additional >= 2) & b.seeds_better & (b.correct_gain_low > 0)
    names = {"reverse": rev, "fraction": frac, "opposite": opposite}
    ix = selected.T.flatten()
    picks = (
        x.iloc[ix]
        .reset_index(drop=True)
        .assign(
            rule=np.repeat(measures, len(selected)),
            position=np.tile(np.arange(1, 6), len(ix) // 5),
            score=scores[ix, np.repeat(np.arange(len(measures)), len(selected))],
        )
    )
    return [u.assign(**names) for u in [b, group, picks]]


def later(x, z, measures):
    if D == "alz":
        col = "confirmation_repeat_positive"
        k = 10
    elif D == "copd":
        col = "repurchase"
        k = 3
    else:
        raise ValueError("No later screen")
    data = x.loc[x[col].notna()].copy()
    if not data.key.is_monotonic_increasing or not np.array_equal(z.key, x.key):
        raise ValueError("Order changed")
    truth = data[col].astype(bool)
    rows = []
    detail = []
    for rule in measures:
        a = data.assign(score=z.loc[data.index, rule], rule=rule)
        selected = (
            a.sort_values(["score", "key"], ascending=[False, True])
            .head(k)
            .assign(position=np.arange(1, k + 1))
        )
        detail.append(selected)
        y = {
            "rule": rule,
            "n": len(a),
            "positive": int(truth.sum()),
            "expected": truth.mean() * k,
            "capacity": k,
            "hits": int(selected[col].sum()),
            "both": int(selected.both.sum()),
            "later_and_both": int((selected[col] & selected.both).sum()),
            "within": int(selected.within.sum()),
            "within_pass": int((selected.within & selected[col]).sum()),
        }
        if D == "copd":
            y.update(
                larger=int(selected.larger.sum()),
                unavailable=int(selected.larger.isna().sum()),
                formation_unavailable=int(selected.formation.isna().sum()),
            )
        else:
            y.update(
                damage=int(selected.damage.sum()),
                damage_unknown=int(selected.damage.isna().sum()),
            )
        rows.append(y)
    return pd.DataFrame(rows), pd.concat(detail, ignore_index=True)


def run(check):
    t, data, z, choices = f.frozen()
    x = panel(t, data)
    obs, _ = endpoints(x, False)
    results = []
    for rev, frac in f.FRACTIONS:

        def subset(table, reverse=rev, fraction=frac):
            return table[
                (table.reverse == reverse) & (table.fraction == fraction)
            ].reset_index(drop=True)

        q = subset(z)
        a = subset(choices)
        results.append(compare(x, q, a, rev, frac))
        if not rev and frac == 1:
            report = pd.DataFrame(
                {"id": f.identifier(t), "outcome": np.where(obs.hit, "pass", "fail")}
            )
            save(ROUND / "outcomes.csv", report, check)
            if D != "osteo":
                summ, detail = later(obs, q, f.rules(q))
                save("followup.csv", summ, check)
                save("followup_picks.csv.gz", detail, check)
            if D == "copd":
                results.append(compare(x, q, a, rev, frac, opposite=True))
    summary, groups, selected = [
        pd.concat(b, ignore_index=True) for b in zip(*results, strict=True)
    ]
    z = summary[
        ~summary.reverse & ~summary.opposite & summary.fraction.eq(1)
    ].set_index("rule")
    test = {
        "practical": bool(z.loc[PRACTICAL, "gain_rule"].all()),
        "search": bool(z.loc[SEARCH, "gain_rule"].all()),
        "comparisons": dict(zip(z.index, z.gain_rule, strict=True)),
    }
    save("decision.json", test, check)
    save("observations.csv.gz", obs, check)
    save("summary.csv", summary, check)
    save("groups.csv", groups, check)
    save("selected.csv.gz", selected, check)
    print(
        D,
        "second",
        int(obs.hit.sum()),
        "both",
        int(obs.both.sum()),
        test["practical"],
        test["search"],
    )
    print(
        z.loc[[PG, *PRACTICAL, *SEARCH], ["hits", "both", "correct"]]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))

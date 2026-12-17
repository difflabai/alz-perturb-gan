"""Evaluate locked predictions on the listed families and report matched gaps."""

import argparse
import json

import numpy as np
import pandas as pd

from features import aggregate, target
from fit import FINAL, RIDGE, K, correlations, inputs, picks
from fixed import HERE, LINE, ROUND, STUDY, emit, frame, read

METHODS = [*FINAL, "Median", *RIDGE]
COUNT = 2000
RANDOM_STATE = 20261217


def paired(draws, systems, endpoints, score):
    # Each column is a method. Each resample includes whole chemical families.
    n = len(draws)
    totals = np.empty((n, systems.shape[1], endpoints.shape[1]))
    cor = np.empty((n, systems.shape[1]))
    for i, k in enumerate(draws):
        if len(k) < K:
            raise ValueError("Resample too small")
        pred = systems.to_numpy()[k]
        order = k[np.argsort(-pred, axis=0, kind="stable")[:K]]
        totals[i] = endpoints[order].sum(axis=0)
        cor[i] = correlations(pred, score[k])
    return totals, cor


def family_draws(family, n=COUNT):
    unique = np.unique(family)
    rng = np.random.default_rng(RANDOM_STATE)
    members = [np.flatnonzero(family == v) for v in unique]
    return [
        np.sort(np.concatenate([members[g] for g in draw]))
        for draw in rng.integers(0, len(members), (n, len(members)))
    ]


def limits(r):
    return np.quantile(r, [0.025, 0.975]).tolist()


def moments(check=False):
    s = frame(HERE / "cohort.csv")
    z = (
        s[s.fold.eq(-1) & s.status.eq("entered")]
        .sort_values("key")
        .reset_index(drop=True)
    )
    f = inputs()
    q = f[f.fold.eq(-1)]
    if not q.key.reset_index(drop=True).equals(z.key):
        raise ValueError("Wrong test cohort")
    pred = frame(HERE / "predictions.csv.gz")
    if not pred.key.equals(f.key):
        raise ValueError("Wrong score table")
    pred = pred[f.fold.eq(-1)].reset_index(drop=True)
    chosen = json.loads((ROUND / "picks.json").read_text())
    if picks(pred) != chosen:
        raise ValueError("Selection drift")
    r = read(HERE / "sources.csv")
    r2 = aggregate(frame(HERE / "lines.csv.gz"))
    pd.testing.assert_frame_equal(r, r2, check_exact=True)
    summary = r[r.purpose.eq("benchmark") & r.scope.eq("all")].sort_values("key")
    if not np.allclose(
        summary[["Median", "Mean", "n"]], f[["Median", "Mean", "n"]], atol=0, rtol=0
    ):
        raise ValueError("Unmatched inputs")
    t = target(z, False)
    cuts = frame("individual_wells/cutoffs.csv").set_index("view").cutoff
    u = z[
        [
            "key",
            "name",
            "family",
            "low",
            "high",
            "lines",
            "lab",
            "free_peak",
            "planned",
            "changes_list",
        ]
    ].merge(t, on="key", validate="1:1")
    u = u.merge(
        summary[["key", "Median", "Mean", "positive", "cleared", "joint"]],
        on="key",
        validate="1:1",
    )
    u["pass_direct"] = u.minimum.gt(cuts.direct)
    u["pass_generated"] = u.generated.gt(cuts.separate)
    u["positive_target"] = u.minimum.gt(0)
    u["positive_source"] = u.Median.gt(0)
    u["pass_source"] = u.Median.gt(cuts.direct)
    u["within"] = u.high.le(u.free_peak)
    u["growth"] = np.select(
        [
            u.high_growth.eq("warning") | u.low_growth.eq("warning"),
            u.high_growth.eq("clear") & u.low_growth.eq("clear"),
        ],
        ["warning", "clear"],
        default="unknown",
    )
    from growth_audit import audit

    u = audit(u, check)
    u["pass_in_range"] = u.pass_direct & u.within
    u["both_clear"] = u.pass_in_range & u.growth.eq("clear")
    u["screen_consistent"] = u.pass_in_range & u.extra_clear
    u["adjusted_mean"] = u.solvent.gt(cuts.direct)
    u["hit_warning"] = u.pass_direct & u.growth.eq("warning")
    u["hit_unknown"] = u.pass_direct & u.growth.eq("unknown")
    u["joint_hit"] = u.pass_direct & u.pass_generated
    if not u.key.equals(pred.key):
        raise ValueError("Wrong labels")
    return u, pred, chosen, r, cuts


def assess(u, pred, chosen):
    cols = [
        "pass_direct",
        "pass_in_range",
        "hit_warning",
        "hit_unknown",
        "both_clear",
        "positive_target",
        "joint_hit",
        "within",
    ]
    out = u[cols].to_numpy(dtype=float)
    y = u.minimum.to_numpy()
    x = pred.drop(columns="key")
    names = x.columns.to_list()
    metric = np.column_stack([out, y / K])
    raw, r = paired([np.arange(len(y))], x, metric, y)
    lo = np.argsort(-x.to_numpy(), axis=0, kind="stable")[:K]
    ticks = raw[0]
    corr = r[0]
    if not np.array_equal(lo.shape, [K, len(names)]):
        raise ValueError("Picks")
    for i, m in enumerate(names):
        if chosen[m] != u.key.iloc[lo[:, i]].tolist():
            raise ValueError("Pick mismatch")

    def idx(name):
        return names.index(name)

    # Baseline is the higher yield of median and old ridge. Show both when tied.
    alt = [idx("Median"), idx("Old ridge")]
    ref = max(alt, key=lambda i: ticks[i, 0])
    samples = family_draws(u.family.to_numpy())
    total, cor = paired(samples, x, metric, y)
    rows = []
    for j, m in enumerate(names):
        b = total[:, j]
        row = dict(
            method=m,
            drugs=len(u),
            families=u.family.nunique(),
            places=K,
            **{k: int(v) for k, v in zip(cols, ticks[j, : len(cols)], strict=True)},
            mean_minimum=ticks[j, -1],
            rho=corr[j],
        )
        for col, values in [("hits", b[:, 0]), ("mean", b[:, -1]), ("rho", cor[:, j])]:
            row[col + "_lo"], row[col + "_hi"] = limits(values)
        row["reference"] = names[ref]
        row["delta"] = int(ticks[j, 0] - ticks[ref, 0])
        row["delta_lo"], row["delta_hi"] = limits(
            b[:, 0] - total[:, alt, 0].max(axis=1)
        )
        row["overlap"] = len(set(chosen[m]) & set(chosen[names[ref]]))
        row["clears_rule"] = bool(
            m in FINAL
            and row["delta"] >= 2
            and row["delta_lo"] > 0
            and ticks[j, 0] >= ticks[idx("Combined ridge"), 0]
            and ticks[j, 1] >= max(ticks[i, 1] for i in alt) + 2
            and ticks[j, 2] <= ticks[ref, 2]
            and ticks[j, 3] <= ticks[ref, 3]
        )
        rows.append(row)
    diffs = []
    for m in FINAL + ["Combined ridge", "New ridge", "Old ridge", "Median"]:
        j = idx(m)
        for i, v in enumerate(names):
            if v == m:
                continue
            b = total[:, j] - total[:, i]
            a = ticks[j] - ticks[i]
            rec = {
                "method": m,
                "against": v,
                "overlap": len(set(chosen[m]) & set(chosen[v])),
            }
            for lab, val, bs in [
                ("hits", int(a[0]), b[:, 0]),
                ("mean", a[-1], b[:, -1]),
                ("rho", corr[j] - corr[i], cor[:, j] - cor[:, i]),
            ]:
                rec[lab] = val
                rec[lab + "_lo"], rec[lab + "_hi"] = limits(bs)
            diffs.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def scope_test(u, r, cuts):
    s = r[r.purpose.eq("benchmark")]
    rows = []
    for typ, d in s.groupby("scope"):
        t = u.drop(columns=["Median", "Mean", "positive", "cleared", "joint"]).merge(
            d, on=["key", "low", "high"], validate="1:1"
        )
        if typ != "all":
            lines = frame(HERE / "lines.csv.gz")
            kept = lines[(lines.scope == typ) & (lines.purpose == "benchmark")]
            projects = read(HERE / "plates.csv.gz")
            matched = kept[["key", "pert_dose"]].drop_duplicates()
            groups = projects[projects.line.eq(LINE) & ~projects.blocked].merge(
                matched, on=["key", "pert_dose"]
            )
            used = kept.assign(project_code=kept.projects.str.split("/")).explode(
                "project_code"
            )
            if len(groups.merge(used, on=["key", "project_code"])):
                raise ValueError("Overlapping project")
        for group, mask in [("any", t.n.ge(3)), ("blood", t.n.ge(3) & t.within)]:
            a = t[mask]
            yes = a.Median.gt(cuts.direct)
            truth = a.pass_direct
            pos = a.Median.gt(0)
            plus = a.positive_target
            rho = (
                float(correlations(a.Median.to_numpy(), a.minimum.to_numpy()))
                if len(a) >= 3
                else np.nan
            )
            rows.append(
                {
                    "projects": typ,
                    "group": group,
                    "at_least_one": len(t if group == "any" else t[t.within]),
                    "drugs": len(a),
                    "families": a.family.nunique(),
                    "hits": int(truth.sum()),
                    "flagged": int(yes.sum()),
                    "true": int((truth & yes).sum()),
                    "missed": int((truth & ~yes).sum()),
                    "false": int((yes & ~truth).sum()),
                    "positive_target": int(plus.sum()),
                    "positive_source": int(pos.sum()),
                    "positive_both": int((pos & plus).sum()),
                    "sign_agree": int((pos == plus).sum()),
                    "mean_base_positive": int(a.average.gt(cuts.direct).sum()),
                    "growth_clear_hits": int((truth & a.growth.eq("clear")).sum()),
                    "rho": rho,
                }
            )
    return pd.DataFrame(rows)


def missing(r, cuts):
    s = frame(HERE / "cohort.csv")
    cols = [
        "key",
        "name",
        "lab",
        "planned",
        "changes_list",
        "free_peak",
        "reference",
        "single_lines",
        "max_lines",
        "blood_low",
        "blood_high",
        "blood_lines",
        "target_also",
        "plan_low",
        "plan_high",
        "plan_cap",
        "exact_once",
        "exact",
        "nearby",
    ]
    u = s[s.fold.lt(0)][cols].copy()
    for label, purposes in [
        ("outside", ["blood"]),
        ("plan", ["near plan", "exact plan"]),
    ]:
        a = r[r.purpose.isin(purposes) & r.scope.eq("all")].copy()
        a["above"] = a.Median.gt(cuts.direct)
        a = a.drop(columns=["scope"]).rename(
            columns=lambda c, tag=label: tag + "_observed_" + c if c != "key" else c
        )
        u = u.merge(a, on="key", how="left", validate="1:1")
    if not (
        u.outside_observed_n.notna()
        == (u.blood_lines.ge(3) & u.lab.eq("Too little data"))
    ).all() or not u.plan_observed_n.notna().equals(u.nearby.gt(0)):
        raise ValueError("Gap counts")
    return u


def run(check=False):
    u, x, chosen, s, cuts = moments(check)
    emit("outcomes.csv", u, check)
    adjudication = pd.DataFrame(
        {"id": u.key, "outcome": np.where(u.pass_direct, "pass", "fail")}
    )
    emit(ROUND / "outcomes.csv", adjudication, check)
    totals, changes = assess(u, x, chosen)
    emit("results.csv", totals, check)
    emit("paired.csv", changes, check)
    gaps = missing(s, cuts)
    emit("gaps.csv", gaps, check)
    groups = scope_test(u, s, cuts)
    emit("support.csv", groups, check)
    print(
        STUDY,
        len(u),
        int(u.pass_direct.sum()),
        int(u.both_clear.sum()),
        "flagged gaps",
        gaps.outside_observed_above.eq(True).sum(),
        "max hits",
        totals.pass_direct.max(),
    )
    print(
        totals[totals.method.isin(METHODS)][
            [
                "method",
                "pass_direct",
                "positive_target",
                "mean_minimum",
                "rho",
                "overlap",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        groups[["projects", "group", "drugs", "hits", "flagged", "true", "rho"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))

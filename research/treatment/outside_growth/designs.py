"""Compare feasible two-level measurement plans with exact, paired screen data."""

import argparse
import sys
from collections import defaultdict
from itertools import combinations

import pandas as pd

from archive_io import BASE, check_lock, emit, read, study
from bridge import roster
from same_cells import assess_pair, blocks, groups, nearby, panel

sys.path.insert(0, str(BASE.parent / "missing_levels"))
import menu
from measurements import load

PREVIOUS = "already proposed"
PANEL = menu.panels
DILUTIONS = (1.1, 1.25, 2.0)


def limits():
    # Do not turn a lower estimate from a new source into the new primary estimate.
    sets = defaultdict(list)
    for r in read("../media_limits/sources.csv").itertuples():
        if not r.active:
            sets[r.key].append(("prior", str(r.record), r.free_min_uM, r.free_max_uM))
    for r in read("../parent_levels/alternatives.csv").itertuples():
        sets[r.key].append(
            ("other groups", r.group_id, r.free_lower_uM, r.free_upper_uM)
        )
    for r in read("../source_check/checked.csv").itertuples():
        sets[r.key].append(("source review", r.arm, r.free_min_uM, r.free_max_uM))
    return sets


def sanger():
    related = {"copd": "A549", "osteo": "THP1", "alz": None}[study()]
    grouped = defaultdict(lambda: defaultdict(list))
    for r in read("../growth_transfer/sanger_results.csv.gz").itertuples():
        if r.identity != "exact" or r.n < 100 or r.control not in ("NC-0", "NC-1"):
            continue
        scores = [r.ptc] + ([getattr(r, related)] if related else [])
        if pd.notna(scores).all() and min(scores) >= 80:
            grouped[r.key][r.source].append(r.level)
    return grouped


def candidates(samples, sources, levels, lo, hi, other):
    # Use the original menu, including all four screens and their nearby warnings.
    for v in menu.menu(samples, levels, lo, hi, other):
        yield dict(origin="earlier screens", **v)
    for source, values in sorted(sources.items()):
        if len(set(values)) != len(values):
            raise ValueError("repeated Sanger dose in source")
        for b, a in combinations(sorted(values), 2):
            if 2 * b <= a <= min(lo, 10):
                yield dict(
                    origin="Sanger",
                    screens=source,
                    n_screens=1,
                    high=a,
                    low=b,
                    **menu.inspect_pair(samples, (a, b), levels, lo, hi, other),
                )


def screen_limits(other, levels, a, b, to_check):
    notes = []
    for name, code, x, y in other:
        if not 0 <= x <= y:
            raise ValueError("bad blood range")
        valid = (
            all(menu.compatible((a, b), ds, x, y) for ds in levels) and to_check <= x
        )
        notes.append((name, code, x, y, valid))
    return notes


def eligibility(row, v, levels, samples, other, warnings, prior):
    a, b = v["high"], v["low"]
    current = bool(prior and (a, b) == prior and v["origin"] == "earlier screens")
    low = row.free_peak_min_uM
    upper = min([low / 2] + [x for _, _, x, _ in other])
    # At least one full series must fit, including the recorded upper (rounded)
    # concentration. The same series must work at both levels.
    if v["origin"] == "Sanger":
        measured = {v["screens"]: a}
    else:
        measured = {}
        for source in v["screens"].split("|"):
            t = [obs for obs in samples[source] if obs["dose"] in (a, b)]
            if len(t) != 2 or any(PANEL.observed(r) != PANEL.KEPT for r in t):
                raise ValueError("earlier support")
            measured[source] = max(a, *(o["upper"] for o in t))
    inside = [name for name, top in measured.items() if top <= upper]
    allowed = screen_limits(other, levels, a, b, min(measured.values()))
    failing = [name + " " + code for name, code, x, y, valid in allowed if not valid]
    lo_ok = all(menu.compatible((a, b), ds, low / 2, low / 2) for ds in levels)
    caution = menu.concern(warnings, a, b)
    hold = menu.caution(
        {"name": row.name, "key": row.key, "growth_plan": row.growth_plan}
    )
    original = bool(
        v["eligible"]
        and v["other_estimates"]
        and v["half_peak"]
        and not hold
        and not v["missed_between"]
        and not caution
    )
    if current and not original:
        raise ValueError("changed original")
    return dict(
        key=row.key,
        name=row.name,
        study=study(),
        **v,
        prior=current,
        earlier_menu=original,
        hold=hold,
        sanger_warning=caution,
        active_low=low,
        active_high=row.free_peak_max_uM,
        older_groups=sum(name == "prior" for name, _, _, _ in other),
        additional_groups=sum(name != "prior" for name, _, _, _ in other),
        smallest=min([low] + [x for _, _, x, _ in other]),
        design_limit=upper,
        tests_fit="|".join(inside),
        tests=len(inside),
        failed_groups="|".join(failing),
        half_compatible=lo_ok,
        qualifies=bool(original and lo_ok and inside and not failing),
    )


def designs():
    now = roster()
    g = now[now.result.eq("Too little data") & now.positive].copy()
    gp = read("../missing_levels/gaps.csv")[["key", "growth_plan"]]
    g = g.merge(gp, on="key", how="left", validate="1:1").fillna({"growth_plan": ""})
    plans = {r.key: (r.high_uM, r.low_uM) for r in read("plans.csv").itertuples()}
    others = limits()
    warns = menu.sanger()
    sg = sanger()
    _cohort, _refs, lab = load()
    _old, screens = PANEL.load()
    designs = []
    for r in g.itertuples():
        levels = [lab[m, r.key] for m in ("profile", "wells")]
        other = others[r.key]
        older = [(x, y) for name, _, x, y in other if name == "prior"]
        samples = screens[r.key]
        for v in candidates(
            samples, sg[r.key], levels, r.free_peak_min_uM, r.free_peak_max_uM, older
        ):
            designs.append(
                eligibility(
                    r, v, levels, samples, other, warns[r.key], plans.get(r.key)
                )
            )
    a = pd.DataFrame(designs).rename(columns={"warning": "prior_warning"})
    if a.prior.sum() != len(plans) or set(a.loc[a.prior, "key"]) != set(plans):
        raise ValueError("lost original")
    old = read("../missing_levels/options.csv")
    earlier = old[
        old.hold.isna()
        & old.sanger_warning.isna()
        & old.missed_between.eq(0)
        & old.half_peak.eq(1)
        & old.eligible.eq(1)
        & old.other_estimates.eq(1)
    ]
    new = a[a.earlier_menu & a.origin.ne("Sanger")]
    merge = ["key", "high", "low", "screens"]
    if len(earlier.merge(new, on=merge, validate="1:1")) != len(earlier):
        raise ValueError("did not reproduce old options")
    return g, a


def evaluate(menu, grids, ref):
    rows = []
    for d in menu.itertuples():
        a, b = d.high, d.low
        scope = nearby(ref.get(d.key, {}), a, b)
        for fold in DILUTIONS:
            for version, g in grids.items():
                options = blocks(g.get(d.key, {}), a, b, d.design_limit, fold)
                fields = assess_pair(options)
                rows.append(
                    dict(
                        plan=d.plan, tolerance=fold, version=version, **scope, **fields
                    )
                )
    return pd.DataFrame(rows)


def choose(df):
    # Look at coverage, not the sign, when choosing levels.
    return df.sort_values(
        ["prior", "tests", "high", "low", "origin", "screens"],
        ascending=[False, False, True, False, True, True],
    ).drop_duplicates("key")


def export(g, a, evals, grids):
    cases = g[["key", "name", "study"]].copy()
    plans = read("plans.csv")[["key", "high_uM", "low_uM", "match", "warning"]].rename(
        columns={
            "high_uM": "original_high",
            "low_uM": "original_low",
            "match": "initial_match",
            "warning": "initial_warning",
        }
    )
    cases = cases.merge(plans, how="left", on="key", validate="1:1")
    keep = [
        "key",
        "qualifies",
        "smallest",
        "additional_groups",
        "failed_groups",
        "design_limit",
    ]
    original = (
        a[a.prior][keep].copy().rename(columns={"qualifies": "original_still_fits"})
    )
    cases = cases.merge(original, how="left", on="key", validate="1:1")
    candidates = evals.merge(a[a.qualifies], on="plan", how="left", validate="m:1")
    if candidates.key.isna().any():
        raise ValueError("wrong conditions")
    chosen = []
    lines = []
    for scope, t in [
        ("earlier screens", candidates[candidates.origin != "Sanger"]),
        ("including Sanger", candidates),
    ]:
        for (fold, version), batch in t.groupby(["tolerance", "version"], sort=False):
            opts = choose(batch[batch.paired])
            chosen.append(opts.assign(scope=scope))
    selected = pd.concat(chosen, ignore_index=True)
    fixed = candidates.query("version=='all' & tolerance==1.25")
    primary = selected.query(
        "scope=='earlier screens' & version=='all' & tolerance==1.25"
    )
    strict = candidates.query("version=='strict' & tolerance==1.25")
    cases["original_same_test"] = cases.key.isin(fixed[fixed.prior & fixed.paired].key)
    cases["other_growth_pair"] = cases.key.isin(fixed.key)
    cases["sanger_pair"] = cases.key.isin(fixed[fixed.origin == "Sanger"].key)
    cases["same_test"] = cases.key.isin(primary.key)
    fields = [
        "key",
        "plan",
        "high",
        "low",
        "tests_fit",
        "at_high",
        "at_low",
        "common_lines",
        "common_assays",
        "high_activity",
        "low_activity",
        "high_line_warnings",
        "low_line_warnings",
        "warning",
        "nearby",
        "warnings",
        "any_low_line",
    ]
    best = primary[fields].copy()
    best["strict"] = best.plan.isin(strict[strict.paired].plan)
    cases = cases.merge(best, on="key", how="left", validate="1:1")
    cases["moved"] = cases.same_test & ~cases.original_same_test
    for r in primary.itertuples():
        opts = blocks(grids["all"][r.key], r.high, r.low, r.design_limit, 1.25)
        lines.extend(
            dict(
                plan=r.plan,
                key=r.key,
                name=r.name,
                at_high=r.at_high,
                at_low=r.at_low,
                **x,
            )
            for x in opts[0].rows
        )
    return cases.sort_values("name", ignore_index=True), selected, pd.DataFrame(lines)


def run(check):
    check_lock()
    g, a = designs()
    a.index.name = "plan"
    a = a.reset_index()
    emit("menu.csv.gz", a, check)
    print(len(g), len(a), a.groupby(["origin", "earlier_menu"]).qualifies.sum())
    grids = dict(groups())
    v = evaluate(a[a.qualifies], grids, panel())
    emit("matches.csv.gz", v, check)
    cases, chosen, lines = export(g, a, v, grids)
    emit("all_designs.csv", cases, check)
    emit("selected.csv.gz", chosen, check)
    emit("shared_lines.csv", lines, check)
    f = cases[cases.original_high.notna() | cases.other_growth_pair]
    emit("experiments.csv", f, check)
    print(f.groupby(["original_same_test", "same_test"]).size())
    print(
        "moved",
        f[f.moved].name.tolist(),
        "Sanger",
        cases[cases.sanger_pair].name.tolist(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)

"""Post-hoc audit. Check other measured growth panels without choosing new levels."""

import argparse
import sys

import numpy as np
import pandas as pd

from cohort import ROOT, STUDY, local, read, save, selective
from judge import Cases, codes, intervals, rate, verify

sys.path.insert(0, str(ROOT / "growth_panels"))
import panels as g


def quality(check):
    _, all_values = g.load()
    u = local("levels.csv")
    links = []
    rows = []
    for r in u.itertuples():
        samples = all_values[r.key]
        flags = g.conflicts(samples, r.dose)
        primary = g.closest(samples[g.PRISM], r.dose)
        if primary["dose"] != r.growth_level or g.observed(primary) != g.KEPT:
            raise ValueError("Original growth mismatch")
        outside = False
        for name in [g.PRISM, g.OLD, *g.SCREENS]:
            z = g.closest(samples[name], r.dose)
            state = g.observed(z)
            if name in g.SCREENS and state == g.KEPT:
                outside = True
            items = [a for a in flags if a["screen"] == name and a != z]
            for j, y in enumerate([z] + items):
                item = {
                    "uid": r.uid,
                    "key": r.key,
                    "name": r.name,
                    "cell": r.cell,
                    "gene_level": r.dose,
                    "screen": name,
                    "closest": j == 0,
                    "decision": g.observed(y),
                }
                if y:
                    for col in (
                        "dose",
                        "n_ptc",
                        "ptc",
                        "net",
                        "lung_ptc",
                        "lung_net",
                        "bone_ptc",
                    ):
                        item[col] = y.get(col)
                links.append(item)
        rows.append(
            {
                "uid": r.uid,
                "key": r.key,
                "name": r.name,
                "cell": r.cell,
                "level": r.dose,
                "plates": r.plates,
                "repeated": r.both >= 2,
                "other_panel": outside,
                "warnings": len(flags),
                "low": " | ".join(sorted({f["screen"] for f in flags})),
                "corroborated": outside and not flags,
            }
        )
    out = pd.DataFrame(rows)
    save("growth_sources.csv", pd.DataFrame(links), check)
    save("sensitivity.csv", out, check)
    return out


def coverage(t, growth):
    for i in [1, 2]:
        t[f"no_warning{i}"] = t[f"uid{i}"].map(growth.warnings).eq(0)
        t[f"outside{i}"] = t[f"uid{i}"].map(growth.corroborated)
    t["no_warning"] = t.no_warning1 & t.no_warning2
    t["outside"] = t.outside1 & t.outside2
    return t


def run(check=False):
    t, p = verify()
    gcheck = quality(check).set_index("uid")
    names = local("coverage.csv").set_index("key").name
    z = t.join(local("outcomes.csv.gz"))
    z = coverage(z[z.set.eq("Primary") & z.swap.eq(0)].copy(), gcheck)
    groups = {"Primary": z, "New": z[z.new]}
    cut = float(
        read("individual_wells/cutoffs.csv").set_index("view").loc["direct", "cutoff"]
    )
    rows = []
    drugs = []
    edges = []
    ranges = []
    for label, r in groups.items():
        if len(r):
            for k in sorted(set(r.left) | set(r.right)):
                w = r[r.left.ne(k) & r.right.ne(k)]
                if len(w):
                    drugs.append(
                        {
                            "scope": label,
                            "excluded": k,
                            "name": names[k],
                            "remaining": len(w),
                            "quarter": rate(
                                codes(w, ["left", "right"]),
                                p.loc[w.index, "Raw"].to_numpy(),
                                w.actual.to_numpy(),
                                25,
                            ),
                        }
                    )
        for tag, s in (
            ("Original", r),
            ("No warnings", r[r.no_warning]),
            ("Other panel too", r[r.outside]),
        ):
            for models in [False, True]:
                u = s[p.loc[s.index, "models"]] if models else s
                methods = ["Raw", "Solvent", "Raw pattern"] + (
                    selective.PG if models else []
                )
                meta = {
                    "scope": label,
                    "subset": tag,
                    "panel": "Models" if models else "All",
                }
                if u.empty:
                    rows.append(
                        dict(
                            **meta,
                            method="Raw",
                            percent=25,
                            eligible=0,
                            retained=0,
                            drugs=0,
                        )
                    )
                    continue
                c = Cases(u, p, methods)
                obs = {}
                for method in methods:
                    for pct in (100, 25):
                        v = c.score(method, pct)
                        obs[method, pct] = v
                        pos = c.rows(method, pct)
                        h = u.iloc[pos]
                        hits = h.second_left.gt(cut).astype(int) + h.second_right.gt(
                            cut
                        ).astype(int)
                        same = np.sign(p.loc[h.index, method]).eq(
                            np.sign(p.loc[h.index, "Raw pattern"])
                        )
                        rows.append(
                            dict(
                                **meta,
                                **v,
                                both_missed=int(hits.eq(0).sum()),
                                one_pass=int(hits.eq(1).sum()),
                                two_pass=int(hits.eq(2).sum()),
                                generated_same_order=int(same.sum()),
                            )
                        )
                        if (
                            not models
                            and tag == "Original"
                            and method == "Raw"
                            and pct == 25
                        ):
                            o = h.copy()
                            o["scope"] = label
                            o["name1"] = o.left.map(names)
                            o["name2"] = o.right.map(names)
                            o["first_ahead"] = np.where(
                                o.first_left > o.first_right,
                                o.name1,
                                np.where(o.first_left < o.first_right, o.name2, "Tie"),
                            )
                            o["repeat_ahead"] = np.where(
                                o.second_left > o.second_right,
                                o.name1,
                                np.where(
                                    o.second_left < o.second_right, o.name2, "Tie"
                                ),
                            )
                            o["credit"] = c.hit[pos, 0]
                            o["repeat_above_target"] = hits
                            o["pattern_same"] = same
                            edges.append(
                                o[
                                    [
                                        "scope",
                                        "left",
                                        "name1",
                                        "right",
                                        "name2",
                                        "d1",
                                        "d2",
                                        "f1",
                                        "f2",
                                        "cell",
                                        "first_ahead",
                                        "repeat_ahead",
                                        "credit",
                                        "new",
                                        "pattern_same",
                                        "repeat_above_target",
                                        "no_warning",
                                        "outside",
                                    ]
                                ]
                                .rename_axis("row")
                                .reset_index()
                            )
                ranges.extend(intervals(c, meta, obs, methods))
    save("warnings.csv", pd.DataFrame(rows), check)
    save("sensitivity_ranges.csv", pd.DataFrame(ranges), check)
    save("deletions.csv", pd.DataFrame(drugs), check)
    choices = pd.concat(edges, ignore_index=True)
    save("selected.csv", choices, check)
    print(STUDY, choices.groupby("scope").credit.agg(["size", "sum"]).to_dict())
    for r in rows:
        if r.get("method") == "Raw" and r["percent"] == 25 and r["panel"] == "All":
            print(
                r["scope"],
                r["subset"],
                r["retained"],
                r["drugs"],
                r.get("both_missed"),
                round(r.get("accuracy", 0), 4),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args().check)

"""Score the fixed cell-screen lists, keeping every unknown choice."""

# isort: off
from register import HERE, PRIMARY, STUDY, e, path, selections
from models import permutation, bounds, holm
# isort: on


def score(check):
    pools, picks = selections(True)
    _, fam, _ = e.inputs()
    comp = e.index(
        (r for r in e.rows(HERE / "comparison.csv") if r["panel"] in PRIMARY),
        ("panel", "key"),
    )
    methods = []
    tests = []
    report = []
    details = []
    for p in PRIMARY:
        ids = pools[p]
        panel = {k: comp[p, k] for k in sorted(ids)}
        if not all(
            r["listed"] == "1" and r["role"] == "listed" for r in panel.values()
        ):
            raise ValueError(p)
        known = {
            k: int(v["outcome"] == "pass")
            for k, v in panel.items()
            if v["outcome"] != "unknown"
        }
        unknown = len(ids) - len(known)
        n = sum(known.values())
        groups = {k: fam[k]["family"] for k in ids}
        lists = picks.get(p, {})
        for k, r in panel.items():
            details.append(
                {
                    "panel": p,
                    "id": k,
                    "name": r["name"],
                    "outcome": r["outcome"],
                    "warning": r["warning"],
                    "family": groups[k],
                    "prior_tau": r["prior_tau"],
                    "prior_rna": r["prior_rna"],
                    "selected_by": "|".join(
                        m for m, choices in lists.items() if k in choices
                    ),
                }
            )
        row = {
            "panel": p,
            "eligible": len(ids),
            "families": len(set(groups.values())),
            "passes": n,
            "unknown": unknown,
            "warnings": sum(r["warning"] == "1" for r in panel.values()),
            "prior_rna": sum(r["prior_rna"] == "True" for r in panel.values()),
            "prior_tau": sum(r["prior_tau"] == "True" for r in panel.values()),
            "methods": len(lists),
            "uniform_low": n * 10 / len(ids) if lists else None,
            "uniform_high": (n + unknown) * 10 / len(ids) if lists else None,
            "selected": len(set().union(*lists.values())),
            "any_selected_pass": len(
                set().union(*lists.values()) & {k for k, y in known.items() if y}
            ),
        }
        report.append(row)
        if not lists:
            continue
        e.save(
            path(p) / "outcomes.csv",
            [{"id": k, "outcome": v["outcome"]} for k, v in panel.items()],
            check,
        )
        for m, ks in lists.items():
            a = [panel[k] for k in ks]
            pos = [x for x in a if x["outcome"] == "pass"]
            methods.append(
                {
                    "panel": p,
                    "method": m,
                    "k": len(a),
                    "hits": len(pos),
                    "misses": sum(x["outcome"] == "fail" for x in a),
                    "unknown": sum(x["outcome"] == "unknown" for x in a),
                    "warnings": sum(x["warning"] == "1" for x in a),
                    "warning_unknown": sum(x["warning"] == "" for x in a),
                    "families": len({groups[k] for k in ks}),
                    "hit_families": len({groups[r["key"]] for r in pos}),
                    "prior_tau": sum(x["prior_tau"] == "True" for x in a),
                    "prior_rna": sum(x["prior_rna"] == "True" for x in a),
                    "in_range": sum(x["within_low"] == "1" for x in a),
                    "pass_in_range": sum(x["within_low"] == "1" for x in pos),
                    "names": "|".join(x["name"] for x in pos),
                }
            )
        for run in e.PG:
            for method, ks in lists.items():
                if run == method:
                    continue
                l = set(lists[run])
                r = set(ks)
                low, hi = bounds(l, r, known)
                ninf, pval = permutation(
                    l & known.keys(), r & known.keys(), known, groups
                )
                tests.append(
                    {
                        "panel": p,
                        "reference": run,
                        "comparison": method,
                        "shared": len(l & r),
                        "low": low,
                        "high": hi,
                        "reference_observed": len(l & known.keys()),
                        "other_observed": len(r & known.keys()),
                        "families_informative": ninf,
                        "swap_observed": pval,
                    }
                )
    for row, pval in zip(tests, holm([v["swap_observed"] for v in tests]), strict=True):
        row["holm"] = pval
    e.save(HERE / "eligible.csv", details, check)
    e.save(HERE / "benchmarks.csv", report, check)
    if methods:
        e.save(HERE / "methods.csv", methods, check)
        e.save(HERE / "differences.csv", tests, check)
    elif (HERE / "methods.csv").exists() or (HERE / "differences.csv").exists():
        raise ValueError("no lists")
    print(
        STUDY,
        [
            (v["panel"], v["eligible"], v["passes"], v["any_selected_pass"])
            for v in report
        ],
    )
    return report, methods, tests


if __name__ == "__main__":
    score(e.checkarg())

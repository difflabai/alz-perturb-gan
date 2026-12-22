"""Build the accessible trial index and study-specific numerical appendix."""

import argparse
import json
from collections import Counter

from iteration_scope import local_imports, require_local

with local_imports():
    from current_v17 import completion_chart as chart

    import completion_audit as audit
    from completion_data import interval
    from completion_source import HERE, OUT, rows, save, stamp, write
require_local(audit, chart)

METHODS = {
    "smooth_3000": "ParticleGAN",
    "zero": "Guess zero",
    "local": "Nearby measured trials",
    "origin": "Line through zero",
    "copy_serious": "Copy serious events",
    "smooth_linear_3000": "Line through generated data",
    "plain_3000": "ParticleGAN without added noise",
    "unpaired_3000": "Break training pairs",
    "smooth_3000_22": "ParticleGAN seed 22",
    "smooth_3000_251": "ParticleGAN seed 251",
    "smooth_750": "ParticleGAN at 750 steps",
    "smooth_1500": "ParticleGAN at 1,500 steps",
}
RANKS = {
    "enrolled": "Largest trials",
    "balanced_generated": "ParticleGAN",
    "balanced_direct": "Measured tissue",
    "balanced_projected": "Compressed tissue",
    "decoded_generated": "ParticleGAN",
    "decoded_direct": "Measured tissue",
    "decoded_projected": "Compressed tissue",
    **{
        f"{path}_{m}": f"{name} · {short}"
        for path, name in [("formation", "Formation"), ("breakdown", "Breakdown")]
        for m, short in [
            ("generated", "ParticleGAN"),
            ("projected", "compressed"),
            ("direct", "measured"),
        ]
    },
}


def read(name):
    return rows(OUT / (name + ".csv"))


def url(t):
    return f"https://clinicaltrials.gov/study/{t}?tab=results"


def link(t):
    return f"[{t}]({url(t)})"


def fmt(v, digits=2):
    if v == "":
        return "—"
    x = round(float(v), digits)
    if not x:
        return "0"
    return f"{x:+.{digits}f}".replace("-", "−")


def both(r):
    if r["ae_per_100"] == "":
        return "—"
    return f"{fmt(r['ae_per_100'])} ({fmt(r['ae_lower'])} to {fmt(r['ae_upper'])})"


def observed(r):
    if r["ae_per_100"] == "":
        return "unknown"
    if float(r["ae_lower"]) >= 2:
        return "lower limit at least 2"
    if float(r["ae_per_100"]) >= 2:
        return "estimate at least 2"
    if float(r["ae_upper"]) >= 2:
        return "below 2 but range reaches 2"
    return "range below 2"


def compile_index():
    reg = {r["trial"]: r for r in read("outcomes")}
    if len(reg) != len(read("outcomes")):
        raise ValueError("Duplicate trial")
    papers, added = audit.recovered(reg)
    refs = {r["trial"]: r["url"] for r in papers if r["measure"] == "exits"}
    inventory = {}
    for trial, row in (reg | added).items():
        source = refs[trial] if trial in added else url(trial)
        n = observed(row)
        flag = row["safety_review"]
        absent = row["ae_per_100"] == ""
        large = n in {"lower limit at least 2", "estimate at least 2"}
        if absent != bool(row["missing"]):
            raise ValueError("Explain unavailable outcomes")
        if not absent:
            counts = [
                int(row[key])
                for key in (
                    "ae_active",
                    "ae_control",
                    "started_active",
                    "started_control",
                )
            ]
            if any(
                abs(float(row["ae_" + k]) - v) > 1e-10
                for k, v in zip(
                    ("per_100", "lower", "upper"), interval(*counts), strict=True
                )
            ):
                raise ValueError("Check group order")
        earlier = row["missing_safety"]
        # The early report attached this time label to the wrong serious-event comparison.
        if trial == "NCT00541658":
            earlier = "deaths|serious counts match 104 weeks"
        inventory[trial] = dict(
            trial=trial,
            drug=row["drug"],
            earlier_flag=flag or "none recorded",
            exit_check=n,
            new_alert=("unknown" if absent else "yes" if large and not flag else "no"),
            concern=row["concern"],
            earlier_gaps=earlier,
            **{
                k: row[k]
                for k in (
                    "ae_per_100",
                    "ae_lower",
                    "ae_upper",
                    "ae_active",
                    "started_active",
                    "ae_control",
                    "started_control",
                    "missing",
                    "period",
                    "title_active",
                    "title_control",
                    "reason",
                    "left_active",
                    "left_control",
                    "serious_per_100",
                    "deaths_per_100",
                    "safety_period",
                    "note",
                )
            },
            source=source,
            registry=url(trial),
        )
        if trial in added:
            inventory[trial]["reason"] = "Adverse-event exits in report"
    return inventory


def chart_rows(records):
    fields = (
        "ae_active",
        "started_active",
        "ae_control",
        "started_control",
        "ae_per_100",
        "ae_lower",
        "ae_upper",
        "source",
    )
    result = []
    for (id_, title, drug), (label, first, second, d, lo, hi) in zip(
        chart.CASES, chart.selected(), strict=True
    ):
        t = "NCT" + id_
        r = records[t]
        if (
            title != label
            or r["drug"] != drug
            or (d, lo, hi) != tuple(float(r[k]) for k in fields[4:7])
            or [v.replace(",", "") for v in (first, second)]
            != [str(r[fields[i]]) + "/" + str(r[fields[i + 1]]) for i in (0, 2)]
        ):
            raise ValueError("Displayed observations disagree")
        result.append(
            dict(trial=t, label=title, drug=drug, **{k: r[k] for k in fields})
        )
    return result


def audits(records):
    out = []
    for allowed in ("registry", "with reports"):
        take = [
            r
            for r in records.values()
            if allowed == "with reports" or r["source"] == r["registry"]
        ]
        early = [r for r in take if r["ae_per_100"] != ""]
        for key, measure in [("ae_per_100", "Estimate"), ("ae_lower", "Lower limit")]:
            for limit in (1, 2, 5):
                high = [r for r in early if float(r[key]) >= limit]
                old = [r for r in high if r["earlier_flag"] != "none recorded"]
                missed = [r for r in high if r not in old]
                out.append(
                    {
                        "scope": allowed,
                        "measure": measure,
                        "threshold": limit,
                        "with_counts": len(early),
                        "large": len(high),
                        "already_flagged": len(old),
                        "missed": len(missed),
                        "missed_trials": "|".join(r["trial"] for r in missed),
                    }
                )
    return out


def same_counts():
    # Exploratory restriction applied only at scoring. Never change a fit or split here.
    source = {r["trial"]: r for r in read("outcomes")}
    trials = [r for r in read("graded") if r["size"] == "full"]

    def match(t):
        row = source[t["trial"]]
        return all(
            int(row["started_" + a]) == int(row["serious_n_" + a])
            for a in ("active", "control")
        )

    scores = []
    for label, use in [
        ("All", trials),
        ("Same group sizes", [r for r in trials if match(r)]),
        ("Different sizes", [r for r in trials if not match(r)]),
    ]:
        groups = Counter(r["key"] for r in use)
        if not groups:
            continue
        for method in METHODS:
            err = sum(
                abs(float(v["y"]) - float(v[method])) / groups[v["key"]] for v in use
            ) / len(groups)
            missed = sum(float(v[method]) < 2 <= float(v["y"]) for v in use)
            false = sum(float(v[method]) >= 2 > float(v["y"]) for v in use)
            scores.append(
                {
                    "scope": label,
                    "method": method,
                    "trials": len(use),
                    "groups": len(groups),
                    "mae": err,
                    "observed": sum(float(v["y"]) >= 2 for v in use),
                    "missed": missed,
                    "false_calls": false,
                    "ids": "|".join(r["trial"] for r in use),
                }
            )
    return scores


def comparison(scores):
    refs = ["zero", "local", "origin", "copy_serious", "smooth_linear_3000"]
    for scope in dict.fromkeys(row["scope"] for row in scores):
        metrics = {row["method"]: row for row in scores if row["scope"] == scope}
        best = min((metrics[m] for m in refs), key=lambda v: v["mae"])
        r = metrics["smooth_3000"]
        yield [
            scope,
            r["trials"],
            r["groups"],
            f"{r['mae']:.3f}",
            f"{best['mae']:.3f}",
            METHODS[best["method"]],
            f"{r['missed']} of {r['observed']}" if r["observed"] else "None to test",
        ]


def report(records, checks, sizes):
    def table(heading, lines):
        return [
            " | ".join(heading),
            " | ".join("---" for _ in heading),
            *[" | ".join(map(str, row)) for row in lines],
            "",
        ]

    orig = sum(r["ae_per_100"] != "" for r in read("outcomes"))
    eligible = [r for r in records.values() if r["ae_per_100"] != ""]
    missing = Counter(r["missing"] for r in records.values() if r["ae_per_100"] == "")
    intro = [
        "# Who left the study? The numbers behind the report",
        "",
        "[What changed for the drugs](COMPLETION.md) · [How to reproduce this](COMPLETION_METHODS.md) · [All trial decisions](completion/review_queue.csv)",
        "",
        f"Of {len(records)} fixed comparisons, {orig} had usable registry counts. Published reports added {len(eligible) - orig}. That left {len(records) - len(eligible)} without a comparable answer. A blank entry never counts as zero.",
        "",
        *table(["Reason for missing counts", "Trials"], missing.most_common()),
        "## Where the earlier flags missed a difference",
        "",
        "Our earlier flags came from deaths, serious events or a recorded concern. Here we count trials with extra exits attributed to adverse events in the first group. The second set of rows requires even the low end of the 95% interval to reach the cutoff. These are prompts to look closer, including when the difference is uncertain.",
        "",
        *table(
            ["Measure per 100", "Cutoff", "Reached it", "Flagged earlier", "Missed"],
            (
                [
                    r["measure"],
                    r["threshold"],
                    r["large"],
                    r["already_flagged"],
                    r["missed"],
                ]
                for r in checks
                if r["scope"] == "with reports"
            ),
        ),
    ]
    missed = [r for r in eligible if r["new_alert"] == "yes"]
    intro.extend(
        table(
            [
                "Trial",
                "First drug",
                "Extra exits per 100 (95% interval)",
                "Missing earlier counts",
            ],
            (
                [
                    link(r["trial"]),
                    r["drug"],
                    both(r),
                    r["earlier_gaps"].replace("|", ", ") or "—",
                ]
                for r in sorted(missed, key=lambda r: -float(r["ae_lower"]))
            ),
        )
    )
    intro.extend(
        [
            "These are the comparisons newly flagged at two. A missing earlier count means that part of our rule could not fire. A dash in the last column means both numeric inputs were present. Check the [exact groups and periods](completion/outcomes.csv), [coverage with both inputs](completion/screen.csv), [registry-only comparison](completion/coverage.csv) and [additional sources](completion/published.csv).",
            "",
            "## What happened to the original picks?",
            "",
            "Each slot keeps the original drug and comparator. We counted it only if the earlier benefit rule passed and the upper limit for extra exits was below the cutoff. A failed benefit test or a lower limit at least as high as the cutoff is a miss. Other cases are unresolved. These checks do not account for all harms.",
            "",
        ]
    )
    a = {
        (r["method"], r["threshold"]): r
        for r in read("results")
        if r["scope"] == "with reports"
    }
    selected = [k for k, x in a if x == "2"]
    intro.extend(
        table(
            [
                "Selection",
                "Slots",
                "Earlier signals",
                "Both at 1",
                "Both at 2",
                "Both at 5",
                "Unresolved at 2",
            ],
            (
                [
                    RANKS[k],
                    a[k, "2"]["slots"],
                    a[k, "2"]["signals"],
                    *[a[k, str(j)]["met_both"] for j in (1, 2, 5)],
                    a[k, "2"]["unresolved"],
                ]
                for k in selected
            ),
        )
    )
    intro.extend(
        [
            "See [every pick and trial](completion/picks.csv) and [how often two lists choose the same drug in the same trial](completion/overlap.csv).",
            "",
            "## Can serious events tell us how many people will leave?",
            "",
            "Each method estimates the difference between groups in people leaving per 100. Error is the mean absolute distance from the recorded difference, averaged first within each drug group. Smaller is better. Missed and false calls count trials at two extra exits per 100. A positive error gap favors the comparison method. The ranges resample drug groups with predictions fixed.",
            "",
        ]
    )
    scopes = json.loads((OUT / "evaluation.json").read_bytes())["scopes"]
    vals = {(r["scope"], r["method"]): r for r in read("errors")}
    f = scopes["full"]
    intro.extend(
        [
            f"The full test held out {f['groups']} groups covering {f['trials']} trials. {f['observed_excess']} trials reached two extra exits per 100. "
            + (
                "The model met the rule for further testing."
                if f["passes"]
                else "ParticleGAN did not meet the rule for further testing."
            ),
            "",
        ]
    )

    def line(name, row):
        gap = (
            "—"
            if name == "ParticleGAN"
            else f"{fmt(row['difference'], 3)} ({fmt(row['lower'], 3)} to {fmt(row['upper'], 3)})"
        )
        return [
            name,
            f"{float(row['mae']):.3f}",
            row["missed_two"],
            row["false_two"],
            gap,
        ]

    intro.extend(
        table(
            [
                "Method",
                "Error",
                "Missed",
                "False calls",
                "ParticleGAN error minus this error (95% interval)",
            ],
            (line(v, vals["full", k]) for k, v in METHODS.items()),
        )
    )
    titles = {
        "half": "Half of training groups",
        "full": "All training groups",
        "narrow": "Closer match in periods",
        "other_windows": "Other periods",
        "within": "Inside training range",
        "outside": "Outside training range",
    }
    intro.extend(
        table(
            [
                "Test",
                "Trials",
                "Groups",
                "ParticleGAN error",
                "Lowest comparison error",
                "Comparison",
            ],
            (
                [
                    title,
                    s["trials"],
                    s["groups"],
                    f"{s['error']:.3f}",
                    f"{s['reference_error']:.3f}",
                    METHODS[s["reference"]],
                ]
                for k, title in titles.items()
                if (s := scopes.get(k))
            ),
        )
    )
    intro.extend(
        [
            "The last four rows, where present, are subsets of the full test using the same predictions. Fewer than five drug groups gives too little information to judge performance. No observed large differences means we could not test the ability to catch them. See [the inputs](completion/pairs.csv), [estimates for each trial](completion/graded.csv), [all errors](completion/errors.csv) and [the effect of omitting each group from scoring](completion/omission.csv).",
            "",
            "## Does matching group size help?",
            "",
            "We also scored the same saved estimates where the serious-event and starting counts match in both groups. Equal numbers can still refer to different people or observation periods. This is an exploratory check made after inspecting the results.",
            "",
            *table(
                [
                    "Comparison",
                    "Trials",
                    "Groups",
                    "ParticleGAN error",
                    "Lowest comparison error",
                    "Comparison method",
                    "ParticleGAN misses",
                ],
                comparison(sizes),
            ),
            "[Group sizes and results for every method](completion/group_sizes.csv) · [Source counts](completion/outcomes.csv)",
            "",
            "## Additional reports checked separately",
            "",
            "These cases were already known when we tested the saved models. Their measured totals count in the trial review above. They never enter training or the main model score. All columns after the drug show differences per 100.",
            "",
            *table(
                [
                    "Trial",
                    "Drug",
                    "Serious events",
                    "Observed exits",
                    "ParticleGAN",
                    "Line",
                    "Nearby trials",
                ],
                (
                    [
                        link(r["trial"]),
                        r["drug"],
                        *[fmt(r[k]) for k in ("x", "y", "smooth", "origin", "local")],
                    ]
                    for r in read("extra_check")
                ),
            ),
            "See the [additional test plan](COMPLETION_ADDITIONS.md), [published counts and time periods](completion/published.csv) and [estimates by split](completion/extra_predictions.csv).",
        ]
    )
    return "\n".join(intro) + "\n"


def run(check):
    audit.run(True)
    for key, digest in json.loads((OUT / "extra.json").read_bytes()).items():
        if stamp((HERE if key.endswith((".py", ".md")) else OUT) / key) != digest:
            raise ValueError("Changed source " + key)
    records = compile_index()
    checks = audits(records)
    sizes = same_counts()
    save(OUT / "group_sizes.csv", sizes, check)
    save(OUT / "coverage.csv", checks, check)
    save(OUT / "chart.csv", chart_rows(records), check)
    save(
        OUT / "review_queue.csv",
        sorted(
            records.values(),
            key=lambda r: (
                r["new_alert"] != "yes",
                r["new_alert"] == "no",
                r["drug"].lower(),
                r["trial"],
            ),
        ),
        check,
    )
    write(
        HERE / "COMPLETION_NUMBERS.md", report(records, checks, sizes).encode(), check
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)

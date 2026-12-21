"""Fix the two add-on choices before scoring the independent trial record."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import vitamin_infer as inf
    from vitamin_infer import HERE, P, publish, read
    from vitamin_panel import CSF, A, E, M, stamp
with local_imports():
    import second_gene_rank as r
require_local(inf, inf.panel, r, r.daily)
LOCK = P / "lock.json"
FILES = ["scores.csv", "comparisons.csv", "forms.csv"]
ROUND = HERE.parents[1] / "rounds" / "2026-12-21-vitamin-e"
MAIN = r.MAIN
NAMES = {
    k + "_" + m: n + " · " + s for k, s in r.RULES.items() for m, n in r.TISSUE.items()
}
PRIOR = "Existing use"
IDS = {E: "vitamin-e-acetate", M: "CHEMBL807"}
META = {
    "title": "Which add-on helped people keep daily skills in TEAM-AD?",
    "endpoint": "At least two points less loss than placebo in daily activities, a 95% interval above zero and adjusted P below .05.",
    "design": "One choice from two known treatments on background therapy. Retrospective. The trial tested a synthetic vitamin E mixture. We averaged eight structures for the model.",
    "source": "research/treatment/current_v17/VITAMIN_PLAN.md",
}


def setting():
    for label in ("named", "neutral"):
        for comparison, substance, nm, other in [
            ("standard", E, 1000, 1000),
            ("csf", E, CSF[E], CSF[M]),
            ("ester", A, 1000, 1000),
        ]:
            yield comparison, label, substance, nm, other


def winner(gap):
    return "tie" if gap == 0 else E if gap > 0 else M


def compare(v):
    if (
        not v.key.is_unique
        or len(v) != 52
        or not np.isfinite(v[list(NAMES)].to_numpy()).all()
    ):
        raise ValueError("Incomplete scores")
    records = []
    details = []
    for setting_name, label, substance, nm, other in setting():
        z = v[v.label == label]
        x = (
            z[(z.molecule == substance) & (z.nm == nm)]
            .set_index("form", verify_integrity=True)
            .sort_index()
        )
        m = z[(z.molecule == M) & (z.nm == other)]
        if (
            set(x.index) != {"RRR", "RRS", "RSR", "RSS", "SRR", "SRS", "SSR", "SSS"}
            or len(m) != 1
        ):
            raise ValueError("Missing structures")
        for method, title in NAMES.items():
            values = x[method]
            b = m[method].item()
            info = {
                "setting": setting_name,
                "label": label,
                "vitamin_form": substance,
                "vitamin_nm": nm,
                "memantine_nm": other,
                "method": method,
                "rule": title,
            }
            for ident, value in values.items():
                details.append(
                    dict(
                        **info,
                        form=ident,
                        vitamin=value,
                        memantine=b,
                        gap=value - b,
                        choice=winner(value - b),
                    )
                )
            for population, s in [
                ("all", values),
                ("2R", values[values.index.str.startswith("R")]),
                ("RRR", values.loc[["RRR"]]),
            ]:
                gap = s.mean() - b
                records.append(
                    dict(
                        **info,
                        group=population,
                        n=len(s),
                        vitamin=s.mean(),
                        lowest=s.min(),
                        highest=s.max(),
                        memantine=b,
                        gap=gap,
                        votes=int((s > b).sum()),
                        ties=int((s == b).sum()),
                        choice=winner(gap),
                    )
                )
    return pd.DataFrame(records), pd.DataFrame(details)


def main(c):
    t = c[c.setting.eq("standard") & c.label.eq("named") & c.group.eq("all")]
    if len(t) != len(NAMES) or not t.rule.is_unique or not t.method.is_unique:
        raise ValueError("Ambiguous rule")
    return t


def picks(c):
    # Preserve the budget even for exact ties and withhold credit for those calls.
    out = {PRIOR: [IDS[M]]}
    for t in main(c).itertuples():
        out[t.rule] = [IDS.get(t.choice, IDS[M])]
    return out


def receipt():
    paths = [
        inf.RECEIPT,
        HERE / "second_gene_rank.py",
        HERE / "everyday_rank.py",
        HERE / "vitamin_rank.py",
        *[P / k for k in FILES],
        ROUND / "round.json",
        ROUND / "picks.json",
    ]
    return {str(f.relative_to(HERE.parents[1])): stamp(f) for f in paths}


def frozen():
    inf.frozen()
    if receipt() != json.loads(LOCK.read_text()):
        raise ValueError("Changed choices")
    tables = [read(P / k) for k in FILES]
    a, b = compare(tables[0])
    publish(P / FILES[1], a, True)
    publish(P / FILES[2], b, True)
    publish(ROUND / "picks.json", picks(a), True)
    return tables


def run(check):
    panel, keys, tissue, data = inf.frozen()
    s = r.scores(keys, tissue, data).rename(columns={"parent": "key"})
    t = panel.merge(s, on="key", how="left", validate="1:1")
    a, b = compare(t)
    for path, table in zip(FILES, [t, a, b], strict=True):
        publish(P / path, table, check)
    publish(ROUND / "round.json", META, check)
    publish(ROUND / "picks.json", picks(a), check)
    publish(LOCK, receipt(), check)
    frozen()
    print(
        a[(a.method == MAIN) & (a.group == "all")][
            ["setting", "label", "vitamin", "memantine", "gap", "votes", "choice"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)

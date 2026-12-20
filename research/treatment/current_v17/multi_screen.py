"""Extend the locked placebo screen using protocols alone. Run from the COPD copy."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trial_effects"))
import registry as reg
import screen
import trial_rank as tr
from registry import save, sha

SNAPSHOT = screen.SNAPSHOT
TARGETS = [
    "generated",
    "direct",
    "projected",
    "abundance",
    "separate",
    "conditional",
    "popularity",
    "other",
]
NEW = {
    "rate": "02138916 02155660 04701983 05037929 05595642",
    "fev1": "00132730 00168831 00168844 00528996 00628862 00676052 00782210 00782509 00792805 00794157 00824382 00891462 00917150 00949975 01001494 01006616 01030965 01045161 01706536 01772134 02040792 02119286 02347761 02347774 02459080 02512510 03345407 03443414 03937479 04072887",
    "global": "01767311 02880956 02956486 03289143 03367403 03518073 04619420",
    "cognition": "00348140 00359944 00423085 00594568 00667810 00814801 01324518 01739348 01955161 02006641 02240693 02245737 02615002 03817684 05026177",
    "density": "00112437 00306189 01992159",
    "fracture": "00680953",
    "walk": "01218126",
    "symptoms": "03034967",
    "short": "00557466 01089127 03118765 00489918 01321723 01457950 01674621",
    "safety": "00510510 00677807 00722046 02406027 03352557",
    "other": "02006576 01862640 03620981 04464564",
}
ORDINAL = {"00348140": 3, "01324518": 2, "00949975": 2}
OMIT = {"short", "safety", "other"}
SUPPORT = {"walk", "symptoms"}
SUBSET = {
    "00132730": [1, 2, 3],
    "00528996": [5],
    "00680953": [1],
    "03367403": [1],
    "01767311": [1, 2, 3, 4, 5],
    "02956486": [1],
}
EXPECTED = {
    "copd": (43, 21, 56, 22, 7),
    "osteo": (8, 5, 9, 4, 0),
    "alz": (28, 3, 25, 24, 13),
}


def folder(d):
    return reg.therapy(d).parent / "current_v17" / "multi"


def placebo(arms):
    return [
        i
        for i, a in enumerate(arms, 1)
        if a.get("type") == "PLACEBO_COMPARATOR"
        or "placebo" in a.get("label", "").lower()
    ]


def multi(x, g):
    p = x["protocolSection"]
    arms = p.get("armsInterventionsModule", {}).get("armGroups", [])
    control = placebo(arms)
    if len(arms) < 3 or len(control) != 1:
        return False
    # Reuse every screen criterion except number of groups.
    mock = [
        arms[control[0] - 1],
        next(a for i, a in enumerate(arms, 1) if i != control[0]),
    ]
    pair = x | {"protocolSection": p | {"armsInterventionsModule": {"armGroups": mock}}}
    return screen.criteria(pair, g)[0] == "review"


def contrast(t, arms, control):
    active = SUBSET.get(t[3:], [i for i in range(1, len(arms) + 1) if i != control])
    if (
        not active
        or sorted(set(active)) != active
        or max(active) > len(arms)
        or control in active
    ):
        raise ValueError(t)
    return active


def inclusion(d, info):
    base = reg.therapy(d)
    previous, _ = screen.screen(d, info, False)
    known = pd.read_csv(base / "screen.csv", keep_default_na=False).set_index("trial")
    new = {"NCT" + h: label for label, nums in NEW.items() for h in nums.split()}
    if len(new) != 79:
        raise ValueError("Duplicate reviews")
    rows = []
    for trial, g in info.groupby("trial"):
        blob = json.loads((reg.ROOT / "protocol" / (trial + ".json")).read_text())
        if multi(blob, g):
            fam = new[trial]
            kind = "several"
            ordinal = ORDINAL.get(trial[3:], 1)
        elif trial in known.index and known.at[trial, "status"] == "smaller_eligible":
            fam = known.at[trial, "family"]
            ordinal = int(known.at[trial, "primary_ordinal"])
            kind = "smaller"
        else:
            continue
        protocol = blob["protocolSection"]
        arms = protocol["armsInterventionsModule"]["armGroups"]
        [control] = placebo(arms)
        e = protocol["outcomesModule"]["primaryOutcomes"][ordinal - 1]
        design = protocol["designModule"]
        status = "exclude" if fam in OMIT else "support" if fam in SUPPORT else "repeat"
        active = [] if status == "exclude" else contrast(trial, arms, control)
        rows.append(
            {
                "trial": trial,
                "parent": g.parent.iloc[0],
                "name": "|".join(sorted(g.name.unique())),
                "source": kind,
                "family": fam,
                "enrolled": int(design["enrollmentInfo"]["count"]),
                "arms": len(arms),
                "placebo": control,
                "active": "|".join(map(str, active)),
                "first": active[0] if active else 0,
                "primary_ordinal": ordinal,
                "measure_sha": screen_hash(e),
                "new_parent": g.parent.iloc[0] not in previous.parent.values,
                "status": status,
            }
        )
    a = pd.DataFrame(rows)
    eligible = a[a.status == "repeat"]
    targets = eligible.sort_values(
        ["enrolled", "trial"], ascending=[False, True]
    ).drop_duplicates("parent")
    a.loc[targets.index, "status"] = "rank"
    actual = (
        *[int(a.source.eq(k).sum()) for k in ("several", "smaller")],
        len(eligible),
        len(targets),
        int(targets.new_parent.sum()),
    )
    if (
        actual != EXPECTED[d]
        or set(previous.trial) & set(a.trial)
        or not a.trial.is_unique
    ):
        raise ValueError((d, actual))
    return a


def screen_hash(v):
    import hashlib

    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()


def target_map(s, include, links, genes, hist, popular, lookup):
    x = include[include.status.eq("rank")].sort_values("parent").copy()
    t = (
        links[links.trial.isin(x.trial)][["parent", "trial", "targetId"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    t["gene"] = t.targetId.map(lookup)
    if t.gene.isna().any() or not t.parent.nunique() == len(x):
        raise ValueError("Lost study links")
    t["unique_symbol"] = t.targetId.isin(genes.target)
    names = t.gene.where(t.unique_symbol)
    old, states = tr.model_tables(s)
    place = folder(s).parent / "context"
    contrasts = pd.read_csv(
        place / "differences.csv.gz",
        float_precision="round_trip",
        keep_default_na=False,
    ).set_index("gene", verify_integrity=True)
    profiles = pd.read_csv(
        place / "profiles.csv.gz", float_precision="round_trip", keep_default_na=False
    ).set_index("gene", verify_integrity=True)
    if not np.isfinite(contrasts.to_numpy()).all() or list(contrasts.columns) != [
        "direct",
        "projected",
        "generated",
    ]:
        raise ValueError("Invalid RNA files")
    for k in contrasts:
        t[k] = names.map(contrasts[k].abs()).fillna(0.0)
    for k in ["separate", "conditional"]:
        t[k] = names.map(old[k].abs()).fillna(0.0)
    t["covered"] = names.isin(contrasts.index)
    t["old_covered"] = names.isin(old.index)
    t["abundance"] = names.map(states.reference).fillna(0.0)
    t["popularity"] = t.targetId.map(popular).fillna(0).astype(int)
    t["other"] = t.targetId.map(hist).fillna(0).astype(int)
    z = t.groupby("parent")
    v = z[[*TARGETS, "covered", "old_covered"]].max()
    v["genes"] = z.gene.agg(lambda a: "|".join(sorted(set(a))))
    ranked = x.merge(v, left_on="parent", right_index=True, validate="1:1", how="left")
    if (
        ranked.isna().any().any()
        or not ranked.parent.is_unique
        or not np.isfinite(ranked[TARGETS].to_numpy()).all()
    ):
        raise ValueError("Missing rankings")
    # Use the same one-to-one mapping and target list for all four CellGemma states.
    symbols = genes.gene[
        genes.gene.isin(contrasts.index) & genes.gene.isin(profiles.index)
    ].sort_values()
    if len(symbols) < 4000 or not symbols.is_unique:
        raise ValueError("Insufficient gene coverage")
    return ranked, t, contrasts.loc[symbols].reset_index()


def run(write):
    if json.loads((reg.ROOT / "protocol_version.json").read_text()) != SNAPSHOT:
        raise ValueError("Protocol snapshot")
    source = reg.frame()
    inventory, hist, popular = tr.inventory()
    genes = tr.symbols()
    lookup = reg.read("target", ["id", "approvedSymbol"]).set_index("id").approvedSymbol
    full = []
    for k in reg.PROJECTS:
        info = source[source.project.eq(k)]
        x = inclusion(k, info)
        d, t, common = target_map(k, x, info, genes, hist, popular, lookup)
        small = tr.structures(d, inventory)
        root = folder(k)
        for name, tbl in [
            ("screen.csv", x),
            ("targets.csv", d),
            ("genes.csv", t),
            ("panel.json", small),
            ("vocabulary.csv.gz", common),
        ]:
            save(root / name, tbl, write)
        files = [
            root.parent / "MULTI_PLAN.md",
            root.parent / "multi_screen.py",
            root.parent / "context/profiles.json",
            root.parent / "context/differences.csv.gz",
            root.parent / "context/profiles.csv.gz",
            *(
                root / n
                for n in (
                    "screen.csv",
                    "targets.csv",
                    "genes.csv",
                    "panel.json",
                    "vocabulary.csv.gz",
                )
            ),
        ]
        save(
            root / "inputs.json",
            {str(p.relative_to(root.parent)): sha(p) for p in files},
            write,
        )
        print(k, len(d), int(d.covered.sum()), len(small), len(common), flush=True)
        full.extend(x[x.source.eq("several")].trial)
    if sorted(full) != sorted("NCT" + z for n in NEW.values() for z in n.split()):
        raise ValueError("Incomplete endpoint selection")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(not p.parse_args().check)

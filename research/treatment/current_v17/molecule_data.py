"""Match the published molecular scores to trial contrasts and keep whole families together."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import outside_fit as previous
    import transfer_inputs as s
require_local(previous, s, previous.a)
a = previous.a
D = s.HELD
HERE = a.HERE
P = HERE / "molecule_forecast"
PLAN = HERE / "MOLECULE_FORECAST_PLAN.md"
LOCK = P / "sources.json"
EXPECTED = {
    "copd": (40, 14, 6, 47, 20),
    "osteo": (12, 9, 3, 14, 11),
    "alz": (26, 20, 17, 41, 32),
}[D]
K = 3 if D == "osteo" else 4
INPUTS = ["generated", "direct", "projected"]
ID = ["trial", "key", "drug", "family", "fold"]
FEATURES = HERE / (
    "hip_forecast/features.csv" if D == "osteo" else "rank_transfer/features.csv"
)
SOURCES = [
    Path(__file__),
    PLAN,
    FEATURES,
    a.OUT / "pairs.csv",
    HERE / "active_models.csv",
    HERE / "active_receipts.py",
    HERE
    / (
        "hip_forecast/prediction.json" if D == "osteo" else "rank_transfer/sources.json"
    ),
]


def source():
    if D == "osteo":
        with local_imports():
            import hip_features
        require_local(hip_features)
        hip_features.frozen()
    else:
        s.locked()
    with local_imports():
        import active_receipts as audit
    require_local(audit)
    audit.run(True, None)


def molecules():
    df = a.read(FEATURES)
    if D == "osteo":
        cols = ["joint_" + t for t in INPUTS]
        out = df[["name", *cols]].copy()
        out.columns = ["key", *INPUTS]
        out["drug"] = out.key
    else:
        cols = ["balanced_" + t for t in INPUTS]
        out = df.loc[df.disease == D, ["parent", "name", "family", *cols]].copy()
        out.columns = ["key", "drug", "family", *INPUTS]
    if (
        not out.key.is_unique
        or not out.drug.is_unique
        or not np.isfinite(out[INPUTS]).all().all()
    ):
        raise ValueError("Duplicate or invalid molecular input")
    return out


def folds(keys):
    if not keys.key.is_unique or not keys.family.str.strip().ne("").all():
        raise ValueError("Repeated parents or missing family")
    counts = Counter(keys.family)
    sizes = [0] * K
    answer = {}
    for name in sorted(counts, key=lambda k: (-counts[k], a.digest(k.encode()))):
        i = sizes.index(min(sizes))
        sizes[i] += counts[name]
        answer[name] = i
    if min(sizes) < 1 or (sum(sizes) - max(sizes) + 1) // 2 < 3:
        raise ValueError("Insufficient training drugs")
    return answer


def panel():
    trials = a.panel()
    data = trials[["trial", "key", "drug", "x", "y"]].copy()
    if D == "osteo":
        data["family"] = trials["group"]
    rows = data.merge(
        molecules(),
        how="left",
        on="key",
        validate="many_to_one",
        indicator=True,
        suffixes=("", "_score"),
    )
    ok = rows._merge == "both"
    if not rows.loc[ok, "drug"].equals(rows.loc[ok, "drug_score"]):
        raise ValueError("Mismatched treatment names")
    x = rows.loc[ok].copy()
    if (
        len(x),
        x.key.nunique(),
        x.family.nunique(),
        len(rows),
        rows.key.nunique(),
    ) != EXPECTED:
        raise ValueError("Unexpected coverage")
    keys = x[["key", "family"]].drop_duplicates()
    x["fold"] = x.family.map(folds(keys))
    missing = rows.loc[~ok, ["trial", "key", "drug"]].assign(
        reason="No molecular score in this panel"
    )
    if not x.trial.is_unique or x["fold"].isna().any() or set(missing.key) & set(x.key):
        raise ValueError("Partial parent coverage")
    return x[[*ID, "x", *INPUTS, "y"]], missing


def inputs(verify=False):
    if verify:
        source()
    data, miss = panel()
    shown = data[[*ID, "x", *INPUTS]]
    return data, {"queries": shown, "unmatched": miss}


def freeze(check, verify=True):
    data, tables = inputs(verify)
    for name, rows in tables.items():
        s.save(P / (name + ".csv"), rows.to_dict("records"), check)
    info = {
        "disease": D,
        "inputs": {str(p.relative_to(HERE)): s.digest(p) for p in SOURCES},
        "published": {k: s.digest(P / (k + ".csv")) for k in tables},
    }
    s.store_json(LOCK, info, check)
    return data


def split(x, fold, half=False):
    if fold not in range(K):
        raise ValueError("Unknown split")
    held = x.loc[x.fold == fold, [*ID, "x", *INPUTS]].copy()
    keys = a.order(x.loc[x.fold != fold, "key"])
    if half:
        keys = keys[: (len(keys) + 1) // 2]
    train = x.loc[x.key.isin(keys)].copy()
    if (
        held.empty
        or train.key.nunique() < 3
        or "y" in held
        or any(set(train[k]) & set(held[k]) for k in ("trial", "key", "family"))
    ):
        raise ValueError("Invalid partition")
    return train, held


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    x = freeze(cli.parse_args().check)
    print(
        D,
        EXPECTED[0],
        "trials",
        [
            (split(x, k, True)[0].key.nunique(), split(x, k)[1].key.nunique())
            for k in range(K)
        ],
    )

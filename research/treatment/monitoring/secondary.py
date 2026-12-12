"""Join only the locked, held predictions to secondary observations."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import budgets
from freeze import FINAL, frozen, table
from participants import HERE, hashed, reader, studies

OTHER = {"alz": "scores", "osteo": "tuned_six", "copd": "program"}


def secondary(study):
    folder = Path(os.environ["SOURCE"])
    if study.disease == "alz":
        src = reader("AD", "rivastigmine/endpoints.py")
        t = src.read(folder / "adclinical/patch.xlsx")
        t = (
            t.assign(key=t.SubjectID.map(hashed))
            .sort_values("key")
            .reset_index(drop=True)
        )
        np.testing.assert_array_equal(t.key, study.key)
        a, d = t.ADAScog_B > 0, t.ADCSADL_B < 0
        ae, _ = src.recorded(t)
        events = {
            "primary": a | d,
            "cognition": a,
            "daily": d,
            "both": a & d,
            "recorded_event": ae,
        }
        observed = t[["ADAScog", "ADAScog_A", "ADCSADL", "ADCSADL_A"]]
    elif study.disease == "osteo":
        t = reader("BONE", "pharmacogenetics/source.py").load(folder / "clinical")
        np.testing.assert_allclose(t.BMDL1, study.features[:, -1])
        np.testing.assert_array_equal(t.NATION, study.fold)
        events = {
            "primary": t.lumbar < -3.1,
            "femoral_decrease": (t.femoral < 0).where(t.femoral.notna()),
        }
        observed = t[["BMDL1", "BMDL2", "lumbar", "femoral", "PERIOD"]]
    elif study.disease == "copd":
        t = reader("LUNG", "activity/trials.py").load(folder / "rehab", "acbt")
        np.testing.assert_array_equal(
            t[["extra", "walk", "cat"]].to_numpy(), study.features[:, :3]
        )
        walk, cat = t.walk_post - t.walk < 25, t.cat - t.cat_post < 2
        short = walk | cat
        events = {
            "primary": short,
            "walk": walk,
            "impact": cat,
            "low_cat": t.cat < 2,
            "extra": t.extra == 1,
            "short_with_d12_3": short | (t.d12 - t.d12_post < 3),
            "short_with_d12_6": short | (t.d12 - t.d12_post < 6),
        }
        observed = t[["walk", "walk_post", "cat", "cat_post", "d12", "d12_post"]]
    else:
        raise KeyError(study.disease)
    np.testing.assert_array_equal(events["primary"], study.outcome)
    return pd.DataFrame(events).astype(float), observed


def select(p, key, arm, separate):
    if not (np.isfinite(p).all() and len(p) == len(np.unique(key)) == len(key)):
        raise ValueError("Bad held group")
    result = np.zeros(len(p), bool)
    w = np.ones((1, len(p)), int)
    for idx, k in budgets(w, arm, separate):
        order = np.lexsort((key[idx], -p[idx]))
        result[np.flatnonzero(idx)[order[: k[0]]]] = True
    assert result.sum() == (len(p) + 2) // 3
    return result


def lists(study, separate, checks):
    methods = (FINAL, "logistic", OTHER[study.disease])
    budget = "within_arm" if separate else "overall"
    selections = {m: np.zeros(len(study.key), bool) for m in methods}
    for fold in sorted(set(study.fold)):
        focus = study.fold == fold
        predictions = frozen(study, fold, "full")
        for m in methods:
            chosen = select(
                predictions[m], study.key[focus], study.arm[focus], separate
            )
            selections[m][focus] = chosen
            x = checks.loc[study.disease, budget, fold, m]
            if (
                x.calls != chosen.sum()
                or x.reached != study.outcome[focus][chosen].sum()
            ):
                raise ValueError("Prior comparison did not replay")
    return budget, selections


def contrast(y, chosen, other):
    together = chosen & other
    a, b = chosen & ~other, other & ~chosen
    assert a.sum() == b.sum()
    return {
        "calls": int(chosen.sum()),
        "common": int(together.sum()),
        "captured_by_both": int(y[together].sum()),
        "only_primary": int(y[a].sum()),
        "only_other": int(y[b].sum()),
        "missed_by_both": int(y[~(chosen | other)].sum()),
    }


def report(write):
    checks = (
        pd.read_csv(HERE / "review.csv", dtype={"held": str})
        .query("size=='full'")
        .set_index(["study", "budget", "held", "model"])
        .sort_index()
    )
    stats, overlap, values = [], [], []
    for d, study in studies().items():
        events, observed = secondary(study)
        for separate in [False, True] if d == "copd" else [False]:
            budget, picks = lists(study, separate, checks)
            for m, chosen in picks.items():
                meta = {"study": d, "budget": budget, "model": m}
                if m != FINAL:
                    overlap.append(
                        {**meta, **contrast(study.outcome, picks[FINAL], chosen)}
                    )
                for side, which in (("on", chosen), ("off", ~chosen)):
                    for frame, data, flag in (
                        (events, stats, True),
                        (observed, values, False),
                    ):
                        for field in frame:
                            x = frame[field].to_numpy()[which]
                            valid = np.isfinite(x)
                            result = (
                                {"events": int(x[valid].sum())}
                                if flag
                                else {"mean": x[valid].mean()}
                            )
                            data.append(
                                {
                                    **meta,
                                    "list": side,
                                    "field": field,
                                    "total": int(which.sum()),
                                    "valid": int(valid.sum()),
                                    "missing": int((~valid).sum()),
                                    **result,
                                }
                            )
    for name, out in zip(
        ["cases", "overlap", "levels"], [stats, overlap, values], strict=True
    ):
        table(name, pd.DataFrame(out), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    report(p.parse_args().write)

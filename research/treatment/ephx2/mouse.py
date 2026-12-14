"""Reanalyze one record per mouse. Never join animals across tasks by row order."""

import argparse
import hashlib
import io
import itertools as it
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import linregress, ttest_ind

from catalog import publish

DIGEST = {
    6: "ffc2d5ff49b9712aab30a19b80e571e744880ba089def6877d5d58c3bf3b87b7",
    8: "ac2dc7cc890d29b07a2d46d48196a7ba8d61fc4b82893ca0f5c8c291d680175e",
    15: "2995fbae0a09146c925bf1b59c2368a669bae7fc51da843e2c88b0a6dc28eb3b",
}


def book(src, n):
    p = src / f"41593_2026_2472_MOESM{n}_ESM.zip"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == DIGEST[n]
    with zipfile.ZipFile(p) as f:
        (name,) = (x for x in f.namelist() if "MACOS" not in x and x.endswith(".xlsx"))
        return openpyxl.load_workbook(
            io.BytesIO(f.read(name)), read_only=True, data_only=True
        )


def table(book, name):
    head, *body = book[name].values
    return pd.DataFrame(body, columns=head)


def holm(ps):
    p = np.asarray(ps)
    assert ((0 <= p) & (p <= 1)).all()
    order = p.argsort()
    out = np.empty_like(p, dtype=float)
    out[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return out


def reassign(a, b):
    # All assignments in one sex, preserving observed group sizes.
    x = np.r_[a, b]
    ix = np.array(list(it.combinations(range(len(x)), len(a))))
    s = x[ix].sum(1)
    return s / len(a) - (x.sum() - s) / len(b)


def sex_effects(data, rng, bounds):
    parts, diff, perm, boot, leave, counts = {}, {}, [], [], [], []
    for sex in ("F", "M"):
        a, b = [
            data.loc[data.sex.eq(sex) & data.active.eq(z), "y"].to_numpy(float)
            for z in (True, False)
        ]
        assert min(len(a), len(b)) >= 2 and np.isfinite(np.r_[a, b]).all()
        for key, v in [("active", a), ("control", b)]:
            parts[sex + "_" + key + "_n"] = len(v)
            parts[sex + "_" + key] = v.mean()
        diff[sex] = float(a.mean() - b.mean())
        parts[sex + "_difference"] = diff[sex]
        perm.append(reassign(a, b))
        by_group = [
            rng.choice(arr, (10000, len(arr)), replace=True).mean(1) for arr in (a, b)
        ]
        boot.append(by_group[0] - by_group[1])
        # Contribution from omitting one value from a single group.
        leave.extend((a.mean() - a) / (len(a) - 1) / 2)
        leave.extend((b - b.mean()) / (len(b) - 1) / 2)
        if bounds:
            assert max(len(a), len(b)) <= 6
            pairs = a[:, None] - b
            counts.append([(pairs > 0).sum() + 0.5 * (pairs == 0).sum(), pairs.size])
    grade = np.mean(list(diff.values()))
    exact = np.add.outer(*perm) / 2
    p = np.mean(np.abs(exact) >= abs(grade) - 1e-11)
    ci = np.quantile(np.mean(boot, axis=0), [0.025, 0.975])
    row = {
        **parts,
        "difference": grade,
        "low": ci[0],
        "high": ci[1],
        "p": p,
        "permutations": exact.size,
        "omit_min": grade + min(leave),
        "omit_max": grade + max(leave),
    }
    if bounds:
        win, n = np.sum(counts, axis=0)
        row.update(
            observed_pairs=int(n),
            compared=win,
            observed_pr=np.mean([w / k for w, k in counts]),
            low_pr=win / 72,
            high_pr=(win + 72 - n) / 72,
        )
    return row


def measure(data, y, name, family, direction=1, bounds=False):
    # Keep raw values and both signs to make the latency convention explicit.
    assert set(data.treat) in ({"EC5026", "control"}, {"EC5026", "Vehicle"})
    src = pd.DataFrame(
        {
            "y": np.array(y, dtype=float),
            "sex": data.sex.str.upper().str[:1].values,
            "active": data.treat.eq("EC5026").values,
        }
    )
    assert set(src.sex) == {"M", "F"} and src.notna().all().all()
    a, b = [src.loc[src.active.eq(z), "y"] for z in (True, False)]
    rng = np.random.default_rng(
        int(hashlib.sha256((family + name).encode()).hexdigest()[:12], 16)
    )
    return {
        "family": family,
        "endpoint": name,
        "n_active": len(a),
        "n_control": len(b),
        "active": a.mean(),
        "control": b.mean(),
        "raw_difference": a.mean() - b.mean(),
        "two_sample_p": ttest_ind(a, b, equal_var=True).pvalue,
        "multiplier": direction,
        **sex_effects(src.assign(y=src.y * direction), rng, bounds),
    }


def behavioral(book):
    d = table(book, "Fig5e-g")
    rows = []
    assert (
        set(d.test) == {"FC", "NOR", "MWM_Probetest"}
        and d.groupby("test").type.nunique().eq(1).all()
    )
    for name, sub in d.groupby("test"):
        rows.append(measure(sub, sub.value, name, "behavior", bounds=True))
    m = table(book, "Fig5g")
    assert m.sample_ID.is_unique and m.test.eq("Latency_s").all()
    days = m[["Day" + str(i) for i in range(1, 6)]]
    assert days.notna().all().all()
    rows.append(measure(m, days.mean(axis=1), "latency_all_days", "behavior", -1, True))
    rows.append(measure(m, days.Day5, "latency_day5", "published_day5", -1, True))
    return rows


def tissue(book):
    d = table(book, "Fig5d").rename(columns={"group": "treat"})
    x = d.iloc[:, 1:4]
    assert x.notna().sum(axis=1).between(2, 3).all()
    assert np.allclose(x.mean(axis=1), d["mean"], rtol=0, atol=1e-7)
    d = d.assign(recomputed=x.mean(axis=1))
    assert d.groupby("sample").treat.nunique().eq(1).all()
    assert not d.duplicated(["sample", "test"]).any()
    sexes = d.pivot(index="sample", columns="test", values="sex")
    assert (sexes.Abeta == sexes.iba1).all()
    assert set(sexes[sexes.nunique(axis=1) > 1].index) == {"5#", "6#"}
    # Use supplied labels first. The process endpoint has seven male controls.
    rows = [
        measure(sub, sub.recomputed, n, "tissue", -1) for n, sub in d.groupby("test")
    ]
    for name, sub in d.assign(sex=d["sample"].map(sexes.Abeta)).groupby("test"):
        rows.append(measure(sub, sub.recomputed, name, "tissue_shared_sex", -1))
    return rows


def lipids(book):
    d = table(book, "Extended Data Fig 6c").rename(columns={"group": "treat"})
    assert not d.duplicated(["Original.Name", "sample", "metabolite"]).any()
    assert len(d) == 304 and d.groupby("Original.Name").metabolite.nunique().eq(8).all()
    assert (
        (d.groupby("Original.Name")[["sex", "treat", "sample"]].nunique() == 1)
        .all()
        .all()
    )
    return [
        measure(sub, sub.Value, matrix + " " + product, "lipid", -1)
        for (matrix, product), sub in d.groupby(["sample", "metabolite"])
    ]


def exposure(book):
    f = table(book, "Extended Data Fig 6a")
    assert len(f) == 9 and f.Sample.is_unique
    x, y = f.Blood.values, f.Brain.values
    r = linregress(x, y)
    slopes = [linregress(np.delete(x, i), np.delete(y, i)).slope for i in range(len(f))]
    ratios = y / x
    reg = pd.DataFrame(
        [
            {
                "pairs": len(f),
                "slope": r.slope,
                "intercept": r.intercept,
                "r": r.rvalue,
                "zero_intercept": x @ y / (x @ x),
                "omit_min": min(slopes),
                "omit_max": max(slopes),
                "median_ratio": np.median(ratios),
                "min_ratio": min(ratios),
                "max_ratio": max(ratios),
            }
        ]
    )
    f = table(book, "Extended Data Fig 6b")
    rows = []
    for sex, sub in f.groupby("sex"):
        assert sub.Time_hr.tolist() == [0, 1, 2, 4, 8, 12, 24, 48]
        blood, brain = [trapezoid(v, sub.Time_hr) for v in (sub.Blood, sub.Brain)]
        rows.append(
            {
                "sex": sex,
                "blood_peak_ng_ml": sub.Blood.max(),
                "brain_peak_ng_g": sub.Brain.max(),
                "blood_auc_48": blood,
                "brain_auc_48": brain,
                "ratio": brain / blood,
                "blood_2h": sub.loc[sub.Time_hr.eq(2), "Blood"].iloc[0],
                "brain_2h": sub.loc[sub.Time_hr.eq(2), "Brain"].iloc[0],
            }
        )
    return reg, pd.DataFrame(rows)


def human(src):
    path = src.parent / "PMC11413051.1.txt"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "2ad4f57f7a4119654de30ef1e545b85f8aa83efe6540b5be87930e90b038abeb"
    )
    text = (
        path.read_text()
        .split("TABLE 5 PK parameters of EC5026", 1)[1]
        .split("Note:", 1)[0]
        .replace("\u2009", " ")
    )
    groups = re.findall(r"(\d+) mg \(N = (\d+)\)", text)
    assert len(groups) == 4

    def values(prefix):
        (line,) = (s for s in text.splitlines() if s.startswith(prefix))
        return np.asarray([float(x.split()[0]) for x in line.strip().split("\t")[1:]])

    peak = values("C max (ng/mL)")
    mw = float(
        json.loads((src / "epids/EC5026.json").read_bytes())["PropertyTable"][
            "Properties"
        ][0]["MolecularWeight"]
    )
    assert mw == 405.4
    return pd.DataFrame(
        {
            "study_mg": [int(g[0]) for g in groups],
            "n": [int(g[1]) for g in groups],
            "geometric_total_peak_ng_ml": peak,
            "geometric_total_peak_nM": peak * 1000 / mw,
            "geometric_total_auc48_ng_h_ml": values("AUC0‐48"),
        }
    )


def main(src, write):
    fig, ed = book(src, 8), book(src, 15)
    outcomes = pd.DataFrame(behavioral(fig) + tissue(fig) + lipids(ed))
    outcomes["holm"] = outcomes.groupby("family").p.transform(holm)
    outcomes.loc[outcomes.family.eq("published_day5"), "holm"] = np.nan
    assert len(outcomes) == 27
    for name, frame in outcomes.groupby("family"):
        keep = [
            "endpoint",
            "n_active",
            "n_control",
            "raw_difference",
            "difference",
            "low",
            "high",
            "p",
            "holm",
            "two_sample_p",
            "omit_min",
            "omit_max",
            "low_pr",
            "high_pr",
        ]
        print(name, frame[keep].round(5).to_string(index=False), sep="\n")
    publish("animals", outcomes, write)
    reg, time = exposure(ed)
    for label, x in [("partition", reg), ("course", time), ("human", human(src))]:
        print(x.round(4).to_string(index=False))
        publish(label, x, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    main(args.folder, args.write)

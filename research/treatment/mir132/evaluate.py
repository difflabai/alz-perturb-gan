"""Score the archived choices and check which signal-, survival- and injury-assays overlap."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import binomtest, hypergeom, rankdata

from rank import NOVEL, REPEAT
from registry import ASSAY, HERE


def matched_null(df, picks):
    """Exact tail under uniform choices without replacement within sequencing batches."""
    pmf = np.ones(1)
    for batch, take in picks.batch.value_counts().items():
        block = df[df.batch.eq(batch)]
        local = hypergeom.pmf(
            np.arange(take + 1), len(block), int(block.signal.sum()), take
        )
        pmf = np.convolve(pmf, local)
    assert np.isclose(pmf.sum(), 1)
    return np.arange(len(pmf)) @ pmf, pmf[int(picks.signal.sum()) :].sum()


def paired_test(a, b):
    # Drop shared choices prior to pairing the rest by rank.
    x = a[~a.code.isin(b.code)].sort_values("rank").signal.to_numpy(bool)
    y = b[~b.code.isin(a.code)].sort_values("rank").signal.to_numpy(bool)
    assert len(x) == len(y)
    wins = int((x & ~y).sum())
    losses = int((~x & y).sum())
    return {
        "common": len(a) - len(x),
        "wins": wins,
        "losses": losses,
        "p": binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue
        if wins + losses
        else 1.0,
    }


def association(data, method):
    # Fixed marginal ranks, with bootstrap uncertainty across whole chemical families.
    x = rankdata(data[method])
    y = rankdata(data.fold)
    z = rankdata(data.published)
    rho = np.corrcoef(x, y)[0, 1]
    m = (
        pd.DataFrame(
            {
                "n": 1.0,
                "x": x,
                "y": y,
                "xx": x * x,
                "yy": y * y,
                "xy": x * y,
                "family": data.family.to_numpy(),
            }
        )
        .groupby("family")
        .sum()
        .to_numpy()
    )
    rng = np.random.default_rng(20261212)
    draws = []
    for _ in range(50):
        reweight = rng.multinomial(len(m), np.repeat(1 / len(m), len(m)), size=100)
        n, sx, sy, xx, yy, xy = (reweight @ m).T
        draws.extend(
            (xy - sx * sy / n) / np.sqrt((xx - sx * sx / n) * (yy - sy * sy / n))
        )
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "method": method,
        "n": len(data),
        "families": len(m),
        "rho": rho,
        "rank_lower": lo,
        "rank_upper": hi,
        "published_rho": np.corrcoef(x, z)[0, 1],
    }


def orthogonal(registry, results):
    """Link by exact parent only. An altered or clinically unverified identity remains unscored."""
    o = pd.read_csv(HERE / "overlap.csv")
    amy = ASSAY / "amyloid_model"
    ab = pd.read_csv(amy / "held_out.csv")
    revised = pd.read_csv(amy / "revised_assay_identities.csv", keep_default_na=False)
    revised_names = set(revised.screen_name)
    mask = ab.assay_names.map(lambda s: bool(set(s.split(" | ")) & revised_names))
    screened = ab.loc[
        ~mask,
        ["parent", "assay_names", "ab42", "ratio", "survival", "amyloid_only", "joint"],
    ]
    n = pd.read_csv(ASSAY / "neuronal_tolerance/market_matches.csv")
    # Retain every recorded sample for a matched parent in the separate safety table.
    active = registry[registry.status.isin(["eligible", "known example"])][
        ["code", "parent"]
    ]
    selection = results.merge(active, on="code", validate="one_to_one")
    matches = selection.merge(
        o[["code", "worst_tau", "worst_viability", "hit"]],
        how="left",
        on="code",
        validate="one_to_one",
    ).merge(screened, on="parent", how="left", validate="one_to_one")
    matched_injury = selection[["code", "parent", "drug"]].merge(
        n, on="parent", how="inner", validate="one_to_many"
    )
    columns = [
        "code",
        "drug",
        "sample",
        "system",
        "pattern",
        "hit_neurite",
        "acc_uM_neurite",
        "hit_cell",
        "acc_uM_cell",
    ]
    keep = [
        "code",
        "drug",
        "reported_name",
        "status",
        "total",
        "fold",
        "signal",
        "published_percentile",
        "worst_tau",
        "worst_viability",
        "hit",
        "assay_names",
        "ab42",
        "ratio",
        "survival",
        "amyloid_only",
        "joint",
    ]
    return matches[keep], matched_injury[columns]


def evaluate():
    raw = pd.read_csv(HERE / "responses.csv", keep_default_na=False, na_values=[""])
    assert set(raw[raw.published.isna()].drug) == {"DMSO"}
    valid = raw[raw.published.notna()].copy()
    valid["signal"] = valid.signal.astype(bool)
    assert valid.loc[valid.status != "control", "fold"].notna().all()
    registry = pd.read_csv(HERE / "registry.csv", keep_default_na=False)
    picks = pd.read_csv(HERE / "picks.csv")
    assert picks.groupby(["comparison", "primary", "method"]).size().eq(10).all()
    metrics = []
    tests = []
    corr = []
    linked = picks.merge(valid, on=["code", "drug"], validate="many_to_one", how="left")
    assert len(linked) == len(picks) and linked.fold.notna().all()
    for subset, file, methods in (
        ("new_connectivity", "novel", NOVEL),
        ("exact_tau_overlap", "overlap", REPEAT),
    ):
        panel = pd.read_csv(HERE / (file + ".csv"))
        panel = panel.merge(
            valid[["code", "fold", "published", "signal", "total"]],
            how="left",
            validate="one_to_one",
            on="code",
        )
        assert panel.signal.notna().all()
        for primary in (True, False):
            choices = linked[linked.comparison.eq(subset) & linked.primary.eq(primary)]
            pool = panel[panel.status.eq("eligible")] if primary else panel
            assert set(choices.code).issubset(pool.code)
            selected = {}
            for method in methods:
                selected[method] = part = choices[choices.method.eq(method)]
                assert len(part) == 10 and part.code.is_unique
                expectation, tail = matched_null(pool, part)
                # Handle zero counts explicitly rather than omit the well or silently add a constant.
                med = valid[valid.drug == "DMSO"].groupby("batch").cpm.median()
                half = (part.target + 0.5) * 1e6 / part.total / part.batch.map(med)
                avg = np.log2(part.fold).mean() if part.fold.gt(0).all() else -np.inf
                metrics.append(
                    {
                        "comparison": subset,
                        "primary": primary,
                        "method": method,
                        "pool": len(pool),
                        "signals": int(pool.signal.sum()),
                        "hits": int(part.signal.sum()),
                        "all_control_hits": int(part.all_controls_signal.sum()),
                        "random": 10 * pool.signal.mean(),
                        "batch_matched_random": expectation,
                        "batch_matched_p": min(1.0, tail),
                        "zero_counts": int(part.target.eq(0).sum()),
                        "mean_log2": avg,
                        "mean_log2_half_count": np.log2(half).mean(),
                        "median_fold": part.fold.median(),
                        "mean_adjusted_percentile": part.published_percentile.mean(),
                    }
                )
                if primary:
                    corr.append(association(pool, method))
            if primary and methods == NOVEL:
                for method in methods[1:]:
                    tests.append(
                        {
                            "baseline": method,
                            **paired_test(selected["network"], selected[method]),
                        }
                    )
    comparison = pd.DataFrame(tests).sort_values("p")
    comparison["holm"] = np.minimum(
        1, np.maximum.accumulate(comparison.p.to_numpy() * np.arange(len(tests), 0, -1))
    )
    comparison = comparison.reset_index(drop=True)
    eligible = valid.loc[valid.status.eq("eligible")].copy()
    eligible["same_name"] = eligible.drug == eligible.reported_name
    eligible["high_depth"] = eligible.total.ge(10000)
    eligible["signal_high_depth"] = eligible.high_depth & eligible.signal
    eligible["published_top5"] = eligible.published_percentile.ge(0.95)
    eligible["signal_and_top5"] = eligible.signal & eligible.published_top5
    batch = (
        eligible.groupby("batch")
        .agg(
            n=("code", "size"),
            identical_names=("same_name", "sum"),
            median_reads=("total", "median"),
            median_fold=("fold", "median"),
            hits=("signal", "sum"),
            all_dmso_hits=("all_controls_signal", "sum"),
            ge_10k=("high_depth", "sum"),
            hits_ge_10k=("signal_high_depth", "sum"),
            also_top5_percent=("signal_and_top5", "sum"),
        )
        .reset_index()
    )
    batch["negative_n"] = batch.batch.map(
        valid[valid.drug.eq("DMSO")].groupby("batch").size()
    )
    batch["positive_n"] = batch.batch.map(
        valid[valid.drug.eq("Forskolin")].groupby("batch").size()
    )
    batch["positive_hits"] = batch.batch.map(
        valid[valid.drug.eq("Forskolin")].groupby("batch").signal.sum()
    )
    matrix, injury = orthogonal(registry, valid)
    return {
        "performance": pd.DataFrame(metrics),
        "rank_checks": pd.DataFrame(corr),
        "comparisons": comparison,
        "batches": batch,
        "scored_picks": linked,
        "joint": matrix,
        "injury": injury,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for name, data in evaluate().items():
        file = HERE / (name + ".csv")
        if args.write:
            data.to_csv(file, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(
                data, pd.read_csv(file), check_dtype=False, rtol=1e-6, atol=1e-8
            )
        print(name, len(data))

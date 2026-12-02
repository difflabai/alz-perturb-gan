"""Train and evaluate structure-only rankings on the frozen chemical-family folds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import scipy
import sklearn
import torch
from scipy.stats import hypergeom, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from torch import nn

from structures import BATCHES, FP_SIZE, load_panel, structure_groups

SEEDS = (17, 39, 73)
MODELS = ("network", "neighbor", "ridge")
HEADS = ("mean_tau", "mean_viability", "worst_tau", "worst_viability")


def network():
    return nn.Sequential(
        nn.Linear(FP_SIZE, 64),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(64, 16),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(16, 4),
    )


def targets(table):
    a, b, v, w = table[BATCHES].to_numpy().T
    return np.column_stack(
        ((a + b) / 2, (v + w) / 2, np.maximum(a, b), np.minimum(v, w))
    )


def margin(pred):
    return np.minimum(-2 - pred[:, 2], pred[:, 3] + 1)


def fit_ensemble(train_x, train_y, test_x, save=None):
    center = train_y.mean(axis=0)
    scale = train_y.std(axis=0).clip(1e-6)
    x, y, test = map(torch.Tensor, (train_x, (train_y - center) / scale, test_x))
    predictions = []
    state = {"center": center, "scale": scale}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = network()
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        for _ in range(80):
            for ix in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                loss = nn.functional.smooth_l1_loss(model(x[ix]), y[ix])
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            predictions.append(model(test).numpy() * scale + center)
        if save:
            state.update(
                {f"{seed}/{k}": t.numpy() for k, t in model.state_dict().items()}
            )
    if save:
        np.savez_compressed(save, **state)
    return np.mean(predictions, axis=0)


def neighbors(similarity, train_y):
    # Training parents are already sorted lexically, including exact similarity ties.
    take = np.argsort(-similarity, axis=1, kind="stable")[:, :5]
    weights = np.take_along_axis(similarity, take, axis=1)
    zero = weights.sum(axis=1) == 0
    weights[zero] = 1.0
    out = (train_y[take] * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[
        :, None
    ]
    out[zero] = train_y.mean(axis=0)
    return out


def random_tail(fold, hits, selected_hits):
    pmf = np.array([1.0])
    for f in range(5):
        subset = hits[fold == f]
        pmf = np.convolve(
            pmf, hypergeom.pmf(np.arange(11), len(subset), int(subset.sum()), 10)
        )
    return float(pmf[selected_hits:].sum())


def group_bootstrap(groups, folds, hit, selection):
    """Conditional precision interval for the fixed out-of-fold shortlist."""
    rng = np.random.default_rng(8721)
    numerator = np.zeros(10000)
    denominator = np.zeros(10000)
    for f in range(5):
        ix = folds == f
        _, g = np.unique(groups[ix], return_inverse=True)
        n = g.max() + 1
        bootstrap = rng.multinomial(n, np.full(n, 1 / n), size=len(numerator))
        numerator += bootstrap @ np.bincount(
            g, weights=hit[ix] * selection[ix], minlength=n
        )
        denominator += bootstrap @ np.bincount(g, weights=selection[ix], minlength=n)
    keep = denominator > 0
    return np.quantile(numerator[keep] / denominator[keep], [0.025, 0.975]).tolist()


def select_by_fold(scores, fold):
    selected = np.zeros(len(scores), dtype=bool)
    for f in range(5):
        ix = np.flatnonzero(fold == f)
        selected[ix[np.argsort(-scores[ix], kind="stable")[:10]]] = True
    return selected


def run(workbook, snapshot, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panel, coverage = load_panel(workbook, snapshot)
    parents = panel.index.tolist()
    features, sim, group, fold = structure_groups(parents)
    y = targets(panel)
    hit = (y[:, 2] < -2) & (y[:, 3] >= -1)
    predictions = {m: np.full_like(y, np.nan) for m in MODELS}
    n_groups = len(np.unique(group))
    cross_max = float(sim[fold[:, None] != fold[None, :]].max())
    assert cross_max < 0.65
    for f in range(5):
        tr, te = fold != f, fold == f
        assert not set(group[tr]).intersection(group[te]) and te.sum() >= 10
        clipped = np.clip(y[tr], -6, 6)
        predictions["network"][te] = fit_ensemble(features[tr], clipped, features[te])
        predictions["neighbor"][te] = neighbors(sim[np.ix_(te, tr)], clipped)
        predictions["ridge"][te] = (
            Ridge(alpha=10, solver="cholesky")
            .fit(features[tr], clipped)
            .predict(features[te])
        )
        print(f"Completed fold {f + 1} with {te.sum()} held-out parents", flush=True)
    table = panel[["cas", "name", "source_rows"]].assign(
        group=group, fold=fold, hit=hit
    )
    for j, head in enumerate(HEADS):
        table[head] = y[:, j]
    stats = {}
    for method, pred in predictions.items():
        assert np.isfinite(pred).all()
        joint = margin(pred)
        selected = select_by_fold(joint, fold)
        count = int(hit[selected].sum())
        assert selected.sum() == 50
        table[method] = joint
        table[method + "_selected"] = selected
        for j, head in enumerate(HEADS):
            table[f"{method}_{head}"] = pred[:, j]
        tau_only = select_by_fold(-pred[:, 2], fold)
        stats[method] = {
            "selected": 50,
            "hits": count,
            "per_fold_hits": [int(hit[selected & (fold == f)].sum()) for f in range(5)],
            "precision": count / 50,
            "average_precision": float(average_precision_score(hit, joint)),
            "random_tail_p": random_tail(fold, hit, count),
            "precision_group_bootstrap_95": group_bootstrap(group, fold, hit, selected),
            "spearman": {
                h: float(spearmanr(pred[:, j], y[:, j]).statistic)
                for j, h in enumerate(HEADS)
            },
            "selected_repeat_tau": int((y[selected, 2] < -2).sum()),
            "selected_repeat_viability": int((y[selected, 3] >= -1).sum()),
            "tau_only_ranking_repeat_tau": int((y[tau_only, 2] < -2).sum()),
            "tau_only_ranking_repeat_joint": int(hit[tau_only].sum()),
        }
    table.to_csv(out / "held_out_predictions.csv", float_format="%.9g")
    fit_ensemble(features, np.clip(y, -6, 6), features[:1], save=out / "network.npz")
    best = stats["network"]
    promoted = (
        best["hits"] >= 3
        and best["random_tail_p"] <= 0.05
        and best["hits"] > max(stats[m]["hits"] for m in ("neighbor", "ridge"))
    )
    result = {
        "study": "Retrospective familial AD neuron tau and ATP at nominal 5 uM",
        "protocol_sha256": hashlib.sha256(
            (Path(__file__).parent / "PROTOCOL.md").read_bytes()
        ).hexdigest(),
        "identity_snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "versions": {
            "rdkit": rdkit.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "coverage": coverage,
        "parents": len(panel),
        "groups": n_groups,
        "largest_group": int(np.bincount(group).max()),
        "folds": [
            {"n": int((fold == f).sum()), "hits": int(hit[fold == f].sum())}
            for f in range(5)
        ],
        "max_cross_fold_tanimoto": cross_max,
        "repeat_hits": int(hit.sum()),
        "prevalence": float(hit.mean()),
        "random_expected_hits": sum(
            10 * float(hit[fold == f].mean()) for f in range(5)
        ),
        "oof_network_fits": 5 * len(SEEDS),
        "full_network_fits": len(SEEDS),
        "promotion_passed": bool(promoted),
        "methods": stats,
    }
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workbook", "snapshot", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.workbook, args.snapshot, args.output)

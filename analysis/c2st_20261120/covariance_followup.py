"""Cross-PC covariance diagnostic on retained development-fold EMPF archives.

Fit real/fake Gaussian classifiers on unique development donors, holding out
both classes for each test donor. Score before and after a fixed PC correlation
map that uses only the generator's original training donors to learn its matrix.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf

import c2st as C
import cli
import features as F

HERE = Path(__file__).resolve().parent


def mean_within_covariance(samples):
    """Average donor covariances equally, centering each target separately."""
    return np.mean([np.cov(np.asarray(x, dtype=np.float64), rowvar=False) for x in samples], axis=0)


def correlation_root(cov, exponent):
    sd = np.sqrt(np.diag(cov))
    if np.any(sd <= 0):
        raise ValueError("PC with zero training variance")
    correlation = cov / np.outer(sd, sd)
    # Fixed shrinkage toward identity for both sources, without development tuning.
    regularized = 0.99 * correlation + 0.01 * np.eye(len(sd))
    values, vectors = np.linalg.eigh(regularized)
    return (vectors * values**exponent) @ vectors.T


def training_map(real, gen_pcs):
    train = np.flatnonzero(~real.is_heldout)
    real_cov = mean_within_covariance(real.pcs[i] for i in train)
    gen_cov = mean_within_covariance(gen_pcs[i].reshape(-1, gen_pcs.shape[-1]) for i in train)
    gen_sd = np.sqrt(np.diag(gen_cov))
    transform = correlation_root(gen_cov, -0.5) @ correlation_root(real_cov, 0.5)
    return transform * (gen_sd[None, :] / gen_sd[:, None])


def gaussian_scores(x, y, folds):
    """Full and diagonal Gaussian likelihood ratios using the same fitted marginals."""
    full = np.empty(len(y))
    diagonal = np.empty(len(y))
    for fold in np.unique(folds):
        test = folds == fold
        full_ll, diag_ll = [], []
        for label in (0, 1):
            fit = LedoitWolf().fit(x[(~test) & (y == label)])
            delta = x[test] - fit.location_
            var = np.diag(fit.covariance_)
            full_ll.append(-0.5 * (np.sum((delta @ fit.precision_) * delta, axis=1)
                                   + np.linalg.slogdet(fit.covariance_)[1]))
            diag_ll.append(-0.5 * (np.sum(delta**2 / var, axis=1) + np.log(var).sum()))
        full[test] = full_ll[1] - full_ll[0]
        diagonal[test] = diag_ll[1] - diag_ll[0]
    return full, diagonal


def mapped_pcs(real, pcs):
    transform = training_map(real, pcs)
    mapped = pcs.copy()
    for index in F.heldout_index(real):
        # Center around all generated cells for this target. Stored PCs and
        # mapped PCs have identical precision and sample shape.
        values = pcs[index].astype(np.float64)
        center = values.mean(axis=(0, 1))
        mapped[index] = (values - center) @ transform + center
    return mapped


def score(real, gen, observed=None, include_map=True):
    x, y, donors = F.build(real, gen, 'cell_pc')
    folds, _ = cli.folds_for(donors, real)
    scores = dict(zip(('full', 'diagonal'), gaussian_scores(x, y, folds)))
    pc_views = {'raw': gen['pcs']}
    if include_map:
        mapped = mapped_pcs(real, gen['pcs'])
        pc_views['mapped'] = mapped
        mapped_x, _, _ = F.build(real, {'pcs': mapped}, 'cell_pc')
        # Refit the detector for the transformed domain using the same donor splits.
        scores['mapped_full'], scores['mapped_diagonal'] = gaussian_scores(mapped_x, y, folds)
    intervals = {}
    if observed is not None:
        from metrics import pc_bag_summary
        from interval_metrics import summarize

        for name, pcs in pc_views.items():
            result = summarize(pc_bag_summary(pcs), observed, real.is_heldout)
            intervals[name] = {key: result[key]['interval_score'] for key in ('mean', 'sd', 'combined')}
    return {
        'interval_scores': intervals,
        'pooled_auc': {key: C.auc(value, y) for key, value in scores.items()},
        'within_donor_auc': {key: C.within_group_auc(value, y, donors) for key, value in scores.items()},
        'heldout_donors': len(np.unique(donors)),
    }


def summarize_confirmation(fits):
    """Equal-weight fit means and directional counts, excluding the pilot."""
    summary = {}
    for arm in ('A', 'B'):
        rows = [row['readouts'][arm] for row in fits if (row['fold'], row['seed']) != (0, 0)]
        auc = {k: np.array([r['pooled_auc'][k] for r in rows]) for k in rows[0]['pooled_auc']}
        intervals = {
            view: {k: np.mean([r['interval_scores'][view][k] for r in rows]) for k in ('mean', 'sd', 'combined')}
            for view in ('raw', 'mapped')
        }
        summary[arm] = {
            'n_fits': len(rows),
            'mean_pooled_auc': {k: value.mean() for k, value in auc.items()},
            'mean_within_donor_auc': {k: np.mean([r['within_donor_auc'][k] for r in rows]) for k in auc},
            'full_above_diagonal': int(np.sum(auc['full'] > auc['diagonal'])),
            'mapped_below_raw_full': int(np.sum(auc['mapped_full'] < auc['full'])),
            'mean_interval_score': intervals,
            'mapped_below_raw_interval_score': {
                k: sum(r['interval_scores']['mapped'][k] < r['interval_scores']['raw'][k] for r in rows)
                for k in ('mean', 'sd', 'combined')
            },
        }
    return summary


def run(root):
    E = cli.evaluator(HERE.parent / 'improve_20261109/r5')
    from architecture_score import observed_summaries

    out = {'schema': 1, 'scope': 'post hoc; reused development donors', 'fits': [], 'pilot_controls': {}}
    records = root / 'runs/coverage_empf_confirm_20261120/scores'
    for fold in range(9):
        cache = root / 'runs/improve_20261109/caches/hvg2000' / f'fold{fold}'
        real = E.load_real(cache)
        observed = observed_summaries(real, 64)
        for seed in range(2):
            record = records / f'fold{fold}/seed{seed}/score.json'
            receipt = json.loads(record.read_text())
            if (receipt['status'], receipt['fold'], receipt['seed']) != ('scored', fold, seed):
                raise ValueError(f'{record}: unexpected fit')
            anchor = receipt['hashes']['cache_anchor']
            if anchor['manifest_sha256'] != real.manifest_sha256:
                raise ValueError(f'{cache}: manifest differs from the completed fit')
            if seed == 0:
                for file, digest in anchor['payload_sha256'].items():
                    if cli.sha(cache / file) != digest:
                        raise ValueError(f'{cache / file}: cache payload differs from the completed fit')
            row = {'fold': fold, 'seed': seed, 'source_score_sha256': cli.sha(record),
                   'cache_manifest_sha256': real.manifest_sha256, 'readouts': {}}
            for arm in ('A', 'B'):
                specs = receipt['readouts']
                label = 'A_cli' if arm == 'A' and 'A_cli' in specs else arm
                spec = specs[label]
                path = root / spec['path']
                if cli.sha(path) != spec['sha256']:
                    raise ValueError(f'{path}: archive differs from the completed fit')
                gen = cli.load_generated(E, path, real)
                evaluation = score(real, gen, observed)
                frozen = receipt['rows'][label]['raw_heldout']
                for key, value in evaluation['interval_scores']['raw'].items():
                    if abs(value - frozen[key]['interval_score']) > 1e-10:
                        raise ValueError(f'{path}: raw {key} score differs from frozen result')
                row['readouts'][arm] = dict(sha256=spec['sha256'], generation_device=spec['generation_device'],
                                            **evaluation)
            out['fits'].append(row)
        if fold == 0:
            for name in ('resample', 'resample_blind'):
                path = root / f'runs/research_20261120/c2st/empirical/{name}.npz'
                digest = cli.sha(path)
                if digest != cli.expected_sha({'path': str(path), 'sha256': 'receipt'}):
                    raise ValueError(f'{path}: reference differs from its generation receipt')
                control = score(real, cli.load_generated(E, path, real), include_map=False)
                out['pilot_controls'][name] = dict(sha256=digest, **control)
    out['confirmation'] = summarize_confirmation(out['fits'])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path, help='checkout containing the retained runs')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    cli.write(args.out, run(args.data_root))

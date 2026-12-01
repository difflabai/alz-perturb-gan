"""Score the pilot-derived interval rule on saved, donor-held-out confirmation bounds."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import calibration_v2
import metrics_blocks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIRM = ROOT / 'analysis/coverage_empf_confirm_20261120'
sys.path.insert(0, str(ROOT / 'analysis/improve_20261109/r5'))
import architecture_score

sys.path.insert(0, str(CONFIRM))
import score as confirmation_score

GROUPS = [('sd', block) for block in metrics_blocks.BLOCKS] + [('combined', 'all')]
METRICS = ('interval_score', 'coverage')
NAMES = [f'{group}_{block}_{metric}' for group, block in GROUPS for metric in METRICS]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'{path} differs from its recorded SHA-256')


def outcomes(bounds, observed):
    if not all(np.isfinite(a).all() for a in (*bounds, observed)):
        raise ValueError('nonfinite bounds or observed donor summary')
    elementwise = metrics_blocks.elementwise(*bounds, observed)
    return np.stack([
        elementwise[metric][..., metrics_blocks.columns(group, block)].mean(axis=(0, 2))
        for group, block in GROUPS for metric in METRICS
    ], axis=-1)


def saved_bounds(directory, label, receipt, real):
    path = directory / f'{label}_crossfitted_intervals.npz'
    checked(path, receipt['crossfitted_intervals_sha256'])
    held = real.is_heldout
    with np.load(path, allow_pickle=False) as archive:
        if not (np.array_equal(real.donors, archive['donors']) and
                np.array_equal(held, archive['is_heldout'])):
            raise ValueError(f'{path}: mismatched donor identities or split')
        return {
            kind: (archive[f'{key}_low'][held], archive[f'{key}_high'][held])
            for kind, key in [('raw', 'raw'), ('split', 'calibrated')]
        }



def readout_bounds(directory, label, receipt, real, obs):
    held = real.is_heldout
    bounds = saved_bounds(directory, label, receipt, real)
    for kind, asymmetric in [('loo', False), ('loo_asym', True)]:
        low, high, _ = calibration_v2.loo_sd(*bounds['raw'], obs[0], real.donors[held],
                                             real.donors[~held], asymmetric=asymmetric)
        bounds[kind] = (low, high)
    return bounds


def hybrid(current, quarter):
    """Use quarter on the first 30 SD coordinates, current elsewhere."""
    pair = []
    for a, b in zip(current, quarter):
        bounds = a.copy()
        bounds[:, 50:80] = b[:, 50:80]
        pair.append(bounds)
    return tuple(pair)


def summarize(values):
    return dict(zip(NAMES, np.round(values.mean(axis=0), 8).tolist()))


def verified_score(directory, fold, seed, cache, scoring_digest):
    score = json.loads((directory / 'score.json').read_text())
    if (score['fold'], score['seed'], score['confirmation_fit'], score['status']) != (fold, seed, True, 'scored'):
        raise ValueError(f'{directory}: invalid confirmation receipt')
    if score['hashes']['experiment_manifest_sha256'] != scoring_digest:
        raise ValueError(f'{directory}: score belongs to a different confirmation')
    cache_pin = score['hashes']['cache_anchor']
    checked(cache / 'manifest.json', cache_pin['manifest_sha256'])
    for path, sha in cache_pin['payload_sha256'].items():
        checked(cache / path, sha)
    return score


def export_intervals(data_root, fold, seed, destination):
    """Export the development predictions for A with separate-tail donor LOO."""
    if (fold, seed) == (0, 0):
        raise ValueError('fold 0 / seed 0 is the pilot, excluded from the 17-fit study')
    name = f'fold{fold}/seed{seed}'
    cache = data_root / 'runs/improve_20261109/caches/hvg2000' / f'fold{fold}'
    directory = data_root / 'runs/coverage_empf_confirm_20261120/scores' / name
    manifest = json.loads((CONFIRM / 'source_manifest.json').read_text())
    score = verified_score(directory, fold, seed, cache, confirmation_score.scoring_digest(manifest))
    real = architecture_score.E.load_real(cache)
    held = real.is_heldout
    ids, train = real.donors[held], real.donors[~held]
    obs = architecture_score.observed_summaries(real, 64)[:, held]
    raw = saved_bounds(directory, 'A', score['rows']['A'], real)['raw']
    low, high, records = calibration_v2.loo_sd(*raw, obs[0], ids, train, asymmetric=True)
    report = json.loads((HERE / 'confirmation_blocks.json').read_text())
    actual = outcomes((low, high), obs).mean(axis=0)
    if (report['score_receipt_sha256'][name] != digest(directory / 'score.json')
            or not np.allclose(actual, report['per_fit'][name]['A_loo_asym'], rtol=0, atol=1e-7)):
        raise ValueError(f'{name}: exported bounds disagree with the scored study')
    with destination.open('wb') as stream:
        np.savez_compressed(
            stream, donors=ids, train_donors=train, low=low, high=high, raw_low=raw[0], raw_high=raw[1],
            calibration_donors=np.array([r['calibration_donors'] for r in records]),
            rank_per_tail=np.array([r['rank'] for r in records]),
            nominal_joint_lower_bound=np.array([r['nominal_coverage'] for r in records]),
            fold=fold, seed=seed, readout=score['readouts']['A']['mode'],
            cache_manifest_sha256=real.manifest_sha256, score_sha256=report['score_receipt_sha256'][name],
            bounds_sha256=score['rows']['A']['crossfitted_intervals_sha256'],
        )


def analyze(data_root):
    source = CONFIRM / 'completion/analysis.json'
    report = json.loads(source.read_text())
    manifest = json.loads((CONFIRM / 'source_manifest.json').read_text())
    scoring_digest = confirmation_score.scoring_digest(manifest)
    per_fit = report['per_fit']
    refs = {(r['fold'], r['seed']): r for r in report['secondary']['empirical_stage_blind']['fits']}
    expected = {(f, s) for f in range(9) for s in range(2)} - {(0, 0)}
    if set(per_fit) != {f'fold{f}/seed{s}' for f, s in expected} or set(refs) != expected:
        raise ValueError('confirmation set or empirical references differ from the declared 17 fits')

    by_fit, by_donor = {}, defaultdict(lambda: defaultdict(list))
    empirical, sources = {}, {}
    max_error = 0.
    for fold in range(9):
        cache = data_root / 'runs/improve_20261109/caches/hvg2000' / f'fold{fold}'
        real = architecture_score.E.load_real(cache)
        observed = architecture_score.observed_summaries(real, 64)[:, real.is_heldout]
        held = real.donors[real.is_heldout]
        for seed in (0, 1):
            if (fold, seed) not in expected:
                continue
            name = f'fold{fold}/seed{seed}'
            directory = data_root / 'runs/coverage_empf_confirm_20261120/scores' / name
            score_path = directory / 'score.json'
            score = verified_score(directory, fold, seed, cache, scoring_digest)
            sources[name] = digest(score_path)
            a, b = [readout_bounds(directory, label, score['rows'][label], real, observed)
                    for label in ('A', 'B')]
            ref = refs[fold, seed]
            ref_path = data_root / ref['reference']
            checked(ref_path, ref['reference_sha256'])
            reference = json.loads(ref_path.read_text())['intervals']['heldout']['percentile']
            empirical[name] = {
                f'{group}_all_{m}': reference[group][m] for group in ('sd', 'combined') for m in METRICS
            }
            by_fit[name] = {}
            for kind in a:
                strategies = {'A': a[kind], 'B': b[kind], 'hybrid': hybrid(a[kind], b[kind])}
                for label, limits in strategies.items():
                    method = f'{label}_{kind}'
                    values = outcomes(limits, observed)
                    by_fit[name][method] = values.mean(axis=0)
                    for donor, row in zip(held, values):
                        by_donor[donor][method].append(row)
                    if label in ('A', 'B') and kind in ('raw', 'split'):
                        printed = per_fit[name][label] if kind == 'raw' else per_fit[name]['calibrated'][label]
                        for group in ('sd', 'combined'):
                            for m in METRICS:
                                actual = values[:, NAMES.index(f'{group}_all_{m}')].mean()
                                max_error = max(max_error, abs(actual - printed[f'{group}_{m}']))
    if max_error > 1e-7:
        raise ValueError(f'disagreement with published all-PC metrics: {max_error}')

    selections = {'all': list(by_fit)}
    for seed in (0, 1):
        selections[f'seed{seed}'] = [name for name in by_fit if name.endswith(f'/seed{seed}')]
    for repeat in sorted({row['repeat'] for row in per_fit.values()}):
        selections[repeat] = [name for name in by_fit if per_fit[name]['repeat'] == repeat]

    # Each row below has equal weight. Only the identity-weighted results
    # first average all the out-of-training predictions of a single donor.
    ids = {d: {k: np.mean(v, axis=0) for k, v in rows.items()} for d, rows in by_donor.items()}
    summary = {}
    contrasts = [('B_raw', 'A_raw'), ('B_split', 'A_split'), ('hybrid_raw', 'A_raw'),
                 ('hybrid_raw', 'B_raw'), ('hybrid_loo_asym', 'A_loo_asym'),
                 ('hybrid_loo_asym', 'B_loo_asym'), ('hybrid_loo_asym', 'A_split')]
    subsets = {k: [by_fit[name] for name in names] for k, names in selections.items()}
    subsets['donor_identity'] = list(ids.values())
    for group, rows in subsets.items():
        summary[group] = {
            'n': len(rows),
            'means': {key: summarize(np.stack([r[key] for r in rows])) for key in rows[0]},
            'lower_score_count': {
                f'{candidate}_vs_{base}': {
                    metric: sum(int(r[candidate][i] < r[base][i]) for r in rows)
                    for i, metric in enumerate(NAMES) if metric.endswith('interval_score')
                }
                for candidate, base in contrasts
            },
        }
    for group, names in selections.items():
        summary[group]['empirical_raw'] = {
            metric: round(float(np.mean([empirical[name][metric] for name in names])), 8)
            for metric in empirical[names[0]]
        }
    return {
        'schema': 1, 'scope': 'exploratory, 17 non-pilot development fits, overlapping training sets',
        'confirmation_sha256': digest(source), 'score_receipt_sha256': sources,
        'max_abs_error_vs_published_aggregate': max_error, 'distinct_heldout_donors': len(ids),
        'heldout_donor_fit_pairs': sum(len(v['A_raw']) for v in by_donor.values()),
        'metric_order': NAMES, 'summary': summary,
        'per_fit': {fit: {k: v.round(8).tolist() for k, v in row.items()} for fit, row in by_fit.items()},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=HERE / 'confirmation_blocks.json')
    parser.add_argument('--export-intervals', type=Path, metavar='OUTPUT.npz',
                        help='export the held-out predictions for A with separate-tail calibration')
    parser.add_argument('--fold', type=int, choices=range(9))
    parser.add_argument('--seed', type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.export_intervals is None:
        if args.fold is not None or args.seed is not None:
            parser.error('--fold and --seed select a fit for --export-intervals')
        args.out.write_text(json.dumps(analyze(args.data_root), indent=1, allow_nan=False) + '\n')
    else:
        if args.fold is None or args.seed is None:
            parser.error('--export-intervals requires --fold and --seed')
        export_intervals(args.data_root, args.fold, args.seed, args.export_intervals)

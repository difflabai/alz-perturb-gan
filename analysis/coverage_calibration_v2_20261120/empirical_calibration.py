"""Apply the same SD calibration to the confirmation's stage-blind reference."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np

from confirm_blocks import (CONFIRM, HERE, ROOT, NAMES, METRICS, architecture_score, checked,
                            calibration_v2, digest, outcomes)
import baselines


def empirical_limits(real, seed):
    # cov_common.empirical_rng uses this stream for folds 0–2; later folds use
    # the baseline's original single stream shared by the two fit seeds.
    def covariance_rng(r, target):
        value = architecture_score.E.MX.stable_seed('covariance-challenge', 20261114,
                                                    r.panel, r.fold, r.donors[target], seed)
        return np.random.default_rng(value)
    stream = patch.object(baselines, '_target_rng', covariance_rng) if real.fold <= 2 else nullcontext()
    with stream:
        cells, _ = baselines.generate('resample_blind', real, M=32, K=256, kpc=64)
    pc_summary = architecture_score.E.MX.pc_bag_summary(cells['pcs'][real.is_heldout].astype(np.float32))
    return np.quantile(pc_summary, [.1, .9], axis=1)


def run_fold(fold, data_root, bounds_dir):
    cache = data_root / 'runs/improve_20261109/caches/hvg2000' / f'fold{fold}'
    completion = json.loads((CONFIRM / 'completion/analysis.json').read_text())
    real = architecture_score.E.load_real(cache)
    ids = real.donors[real.is_heldout]
    train = real.donors[~real.is_heldout]
    observed = architecture_score.observed_summaries(real, 64)[:, real.is_heldout]
    references = completion['secondary']['empirical_stage_blind']['fits']
    output = {}
    for ref in sorted((r for r in references if r['fold'] == fold), key=lambda r: r['seed']):
        seed = ref['seed']
        path = data_root / ref['reference']
        checked(path, ref['reference_sha256'])
        published = json.loads(path.read_text())
        checked(cache / 'manifest.json', published['fingerprint']['cache_sha256'])
        local = bounds_dir / (ref['reference_sha256'] + '.npz')
        if local.exists():
            with np.load(local, allow_pickle=False) as archive:
                if (not np.array_equal(archive['donors'], ids)
                        or not np.array_equal(archive['train_donors'], train)
                        or not np.array_equal(archive['observed'], observed)
                        or str(archive['cache_manifest_sha256']) != real.manifest_sha256):
                    raise ValueError(f'{local}: empirical inputs differ from the evaluation fold')
                raw_bounds = archive['low'], archive['high']
        else:
            raw_bounds = empirical_limits(real, seed)
        pair = f'fold{fold}/seed{seed}'
        scores = {}
        for method, limits in [('raw', raw_bounds)] + [
            (label, calibration_v2.loo_sd(*raw_bounds, observed[0], ids, train, asymmetric=asym)[:2])
            for label, asym in [('loo', False), ('loo_asym', True)]
        ]:
            row = outcomes(limits, observed).mean(axis=0)
            scores[method] = dict(zip(NAMES, row.round(8)))
        saved = published['intervals']['heldout']['percentile']
        error = max(abs(saved[group][m] - scores['raw'][f'{group}_all_{m}'])
                    for group in ('sd', 'combined') for m in METRICS)
        if error > 1e-7:
            raise ValueError(f'{pair}: empirical recomputation differs from frozen raw metrics ({error})')
        if not local.exists():
            with NamedTemporaryFile(dir=bounds_dir, suffix='.npz', delete=False) as tmp:
                np.savez_compressed(tmp, donors=ids, train_donors=train, observed=observed,
                                    low=raw_bounds[0], high=raw_bounds[1],
                                    cache_manifest_sha256=real.manifest_sha256)
            Path(tmp.name).replace(local)
        output[pair] = dict(reference_sha256=digest(path), max_abs_error_vs_raw=error, scores=scores)
    return output


def summarize(per_fit, model_file):
    model = json.loads(model_file.read_text())
    if set(model['per_fit']) != set(per_fit):
        raise ValueError('empirical and model fit sets differ')
    groups = {'all': sorted(per_fit)}
    for seed in (0, 1):
        groups[f'seed{seed}'] = [fit for fit in per_fit if fit.endswith(f'/seed{seed}')]
    summary = {}
    for group, names in groups.items():
        result = {}
        for method in ('raw', 'loo', 'loo_asym'):
            result[method] = {}
            for metric in (f'{group}_all_{m}' for group in ('sd', 'combined') for m in METRICS):
                empirical = np.array([per_fit[n]['scores'][method][metric] for n in names])
                row = {'empirical': float(empirical.mean()), 'fits': len(names)}
                for arm in ('A', 'B', 'hybrid'):
                    model_values = np.array([model['per_fit'][n][f'{arm}_{method}'][NAMES.index(metric)]
                                             for n in names])
                    row[arm] = float(model_values.mean())
                    row[f'{arm}_lower'] = int((model_values < empirical).sum())
                result[method][metric] = row
        summary[group] = result
    return dict(scope='Matched development data, correction and split; repeated donors and training sets.',
                confirmation_blocks_sha256=digest(model_file), summary=summary, per_fit=per_fit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--fold', type=int, choices=range(9), help='save one fold for later assembly')
    parser.add_argument('--fold-dir', type=Path, required=True, help='local directory for intermediate fold JSON')
    parser.add_argument('--bounds-dir', type=Path, required=True, help='local verified empirical bounds cache')
    parser.add_argument('--out', type=Path, default=HERE/'confirmation_empirical.json')
    args = parser.parse_args()
    if args.fold is not None:
        args.fold_dir.mkdir(exist_ok=True, parents=True)
        part = args.fold_dir/f'fold{args.fold}.json'
        args.bounds_dir.mkdir(exist_ok=True, parents=True)
        part.write_text(json.dumps(run_fold(args.fold, args.data_root, args.bounds_dir), allow_nan=False))
    else:
        fits = {}
        for fold in range(9):
            fits.update(json.loads((args.fold_dir/f'fold{fold}.json').read_text()))
        args.out.write_text(json.dumps(summarize(fits, HERE/'confirmation_blocks.json'),
                                       indent=1, allow_nan=False) + '\n')

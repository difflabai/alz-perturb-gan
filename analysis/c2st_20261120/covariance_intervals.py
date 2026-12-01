"""Export train-donor-corrected marginal PC intervals or test their interaction with the A/B split."""
import argparse
import json
from pathlib import Path

import numpy as np

import cli
from covariance_followup import HERE, mapped_pcs


def interval_views(real, gen):
    from interval_metrics import bounds
    from metrics import pc_bag_summary

    original = gen['pcs'][real.is_heldout]
    corrected = mapped_pcs(real, gen['pcs'])[real.is_heldout]
    return [bounds(pc_bag_summary(pcs)) for pcs in (original, corrected)]


def combine(raw, corrected, quarter=None):
    """Original mean coordinates, corrected SDs, optional quarter on PC1–30 SDs."""
    out = []
    for i, original in enumerate(raw):
        result = original.copy()
        dim = original.shape[-1] // 2
        result[:, dim:] = corrected[i][:, dim:]
        if quarter is not None:
            if dim != 50:
                raise ValueError('the pilot A/B coordinate split is defined only for PCA50')
            result[:, 50:80] = quarter[i][:, 50:80]
        out.append(result)
    return tuple(out)


def score_bounds(bounds, observed):
    from interval_metrics import interval_score

    values = interval_score(*bounds, observed)
    return {key: float(values[..., part].mean()) for key, part in
            [('mean', slice(0, 50)), ('sd', slice(50, 100)), ('combined', slice(0, 100))]}


def write_export(out, real, bounds, method, **sources):
    low, high = bounds
    with out.open('xb') as stream:
        np.savez_compressed(stream, schema='pc-covariance-intervals/1', donors=real.donors[real.is_heldout],
                            low=low, high=high, alpha=.2, mean_columns=low.shape[1] // 2,
                            sd_columns=low.shape[1] // 2, method=method, **sources)


def export(cache, generated, out):
    E = cli.evaluator(HERE.parent / 'improve_20261109/r5')
    real = E.load_real(cache)
    raw, mapped = interval_views(real, cli.load_generated(E, generated, real))
    write_export(out, real, combine(raw, mapped), 'original mean and mapped SD',
                 cache_manifest_sha256=cli.sha(cache / 'manifest.json'), generated_sha256=cli.sha(generated))


def saved_bounds(path, digest, real):
    if cli.sha(path) != digest:
        raise ValueError(f'{path}: frozen A bounds digest differs')
    with np.load(path, allow_pickle=False) as saved:
        if (not np.array_equal(saved['donors'], real.donors)
                or not np.array_equal(saved['is_heldout'], real.is_heldout)):
            raise ValueError(f'{path}: donor split differs')
        return tuple(saved[k][real.is_heldout] for k in ('raw_low', 'raw_high'))


def export_hybrid(root, fold, seed, out):
    """Recreate the exact common-stream follow-up for a scored development fit."""
    E = cli.evaluator(HERE.parent / 'improve_20261109/r5')
    scores = json.loads((HERE / 'results/covariance_interval_interaction.json').read_text())
    row = next((r for r in scores['fits'] if (r['fold'], r['seed']) == (fold, seed)), None)
    if row is None:
        raise ValueError('the requested fit is outside the 17-fit follow-up')
    directory = root / f'runs/coverage_empf_confirm_20261120/scores/fold{fold}/seed{seed}'
    receipt_file = directory / 'score.json'
    if cli.sha(receipt_file) != row['score_receipt_sha256']:
        raise ValueError(f'{receipt_file}: differs from the scored study')
    receipt = json.loads(receipt_file.read_text())
    path = root / receipt['readouts']['B']['path']
    if cli.sha(path) != receipt['readouts']['B']['sha256']:
        raise ValueError(f'{path}: archive differs from scored readout B')
    cache = root / f'runs/improve_20261109/caches/hvg2000/fold{fold}'
    for filename, digest in receipt['hashes']['cache_anchor']['payload_sha256'].items():
        if cli.sha(cache / filename) != digest:
            raise ValueError(f'{cache / filename}: differs from the scored cache')
    real = E.load_real(cache)
    if real.manifest_sha256 != receipt['hashes']['cache_anchor']['manifest_sha256']:
        raise ValueError(f'{cache}: manifest differs from the scored study')
    cpu = saved_bounds(directory / 'A_crossfitted_intervals.npz', receipt['rows']['A']['crossfitted_intervals_sha256'],
                       real)
    _, mapped = interval_views(real, cli.load_generated(E, path, real))
    write_export(out, real, combine(cpu, cpu, mapped), 'CPU A with mapped B on PC1-30 SD',
                 cache_manifest_sha256=real.manifest_sha256, generated_sha256=receipt['readouts']['B']['sha256'],
                 source_a_bounds_sha256=receipt['rows']['A']['crossfitted_intervals_sha256'],
                 source_score_sha256=row['score_receipt_sha256'])


def interaction(root):
    E = cli.evaluator(HERE.parent / 'improve_20261109/r5')
    from architecture_score import observed_summaries

    first = json.loads((HERE / 'results/covariance_followup.json').read_text())
    fits = []
    for fold in range(9):
        cache = root / 'runs/improve_20261109/caches/hvg2000' / f'fold{fold}'
        real = E.load_real(cache)
        observed = observed_summaries(real, 64)[:, real.is_heldout]
        for earlier in [r for r in first['fits'] if r['fold'] == fold]:
            seed = earlier['seed']
            if (fold, seed) == (0, 0):
                continue
            directory = root / f'runs/coverage_empf_confirm_20261120/scores/fold{fold}/seed{seed}'
            receipt_file = directory / 'score.json'
            if cli.sha(receipt_file) != earlier['source_score_sha256']:
                raise ValueError(f'{receipt_file}: differs from the covariance follow-up')
            receipt = json.loads(receipt_file.read_text())
            views = {}
            for arm, label in [('A', 'A_cli'), ('B', 'B')]:
                path = root / receipt['readouts'][label]['path']
                if cli.sha(path) != earlier['readouts'][arm]['sha256']:
                    raise ValueError(f'{path}: differs from the covariance follow-up')
                views[arm] = interval_views(real, cli.load_generated(E, path, real))
                for key, bounds in zip(('raw', 'mapped'), views[arm]):
                    current = score_bounds(bounds, observed)
                    previous = earlier['readouts'][arm]['interval_scores'][key]
                    if any(abs(current[k] - previous[k]) > 1e-10 for k in current):
                        raise ValueError(f'{path}: {key} pure-arm interval scores differ')
            cpu = saved_bounds(directory / 'A_crossfitted_intervals.npz',
                               receipt['rows']['A']['crossfitted_intervals_sha256'], real)
            a_raw, a_mapped = views['A']
            b_raw, b_mapped = views['B']
            scores = {
                'cpu_original': score_bounds(combine(cpu, cpu, b_raw), observed),
                'cpu_map_b_only': score_bounds(combine(cpu, cpu, b_mapped), observed),
                'cli_original': score_bounds(combine(a_raw, a_raw, b_raw), observed),
                'cli_map_both_sd': score_bounds(combine(a_raw, a_mapped, b_mapped), observed),
            }
            fits.append({'fold': fold, 'seed': seed, 'score_receipt_sha256': earlier['source_score_sha256'],
                         'interval_scores': scores})
    summary = {name: {k: np.mean([r['interval_scores'][name][k] for r in fits])
                      for k in ('mean', 'sd', 'combined')} for name in fits[0]['interval_scores']}
    count = {}
    for name, base in [('cpu_map_b_only', 'cpu_original'), ('cli_map_both_sd', 'cli_original')]:
        count[name] = sum(r['interval_scores'][name]['combined'] < r['interval_scores'][base]['combined']
                          for r in fits)
    return {'scope': 'post hoc development sensitivity; 17 previously studied fits', 'fits': fits,
            'mean_interval_score': summary, 'lower_combined_than_own_original': count}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('export', help='write 80% marginal intervals for held-out development donors')
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--generated', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p = sub.add_parser('export-hybrid', help='export the common-stream A/B interval sensitivity for a scored fit')
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--fold', required=True, type=int, choices=range(9))
    p.add_argument('--seed', required=True, type=int, choices=(0, 1))
    p.add_argument('--out', required=True, type=Path)
    p = sub.add_parser('interaction', help='evaluate the previously specified A/B interval split')
    p.add_argument('--data-root', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        export(args.cache, args.generated, args.out)
    elif args.command == 'export-hybrid':
        export_hybrid(args.data_root, args.fold, args.seed, args.out)
    else:
        cli.write(args.out, interaction(args.data_root))

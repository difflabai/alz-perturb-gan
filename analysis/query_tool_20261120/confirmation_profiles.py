"""Score pooled CLEC5A stage profiles on retained default-readout confirmation archives."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

import common as C

GENE = 'CLEC5A'
READOUT = 'cellshape@0.5:biascal:stagehalf'


def check_file(path, digest):
    found = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            found.update(block)
    if found.hexdigest() != digest:
        raise ValueError(f'input checksum differs: {path}')


def stage_summary(means):
    means = np.asarray(means, dtype=float)
    if means.shape != (4,) or not np.isfinite(means).all():
        raise ValueError('expected four finite stage means')
    return dict(stage_means=means.tolist(), high_minus_not_ad=float(means[3] - means[0]),
                peak_stage=C.STAGES[int(means.argmax())])


def observed(cache, anchor):
    check_file(cache / 'manifest.json', anchor['manifest_sha256'])
    donors = {}
    for split in ('train', 'heldout'):
        for fname in ('counts.npz', 'metadata.npz'):
            rel = f'{split}/{fname}'
            check_file(cache / rel, anchor['payload_sha256'][rel])
        with np.load(cache / split / 'metadata.npz', allow_pickle=False) as meta:
            genes = meta['genes'].tolist()
            counts = sparse.load_npz(cache / split / 'counts.npz').tocsr()
            if counts.shape != (len(meta['donor']), len(genes)):
                raise ValueError('observed count axes differ from metadata')
            if GENE not in genes:
                return None
            gene_counts = counts[:, genes.index(GENE)].toarray().ravel()
            library = np.asarray(counts.sum(axis=1)).ravel()
            expression = np.log1p(gene_counts * (1e4 / np.maximum(library, 1)))
            labels = meta['donor']
            for donor, cond in zip(meta['donors'], meta['raw_c']):
                if donor in donors:
                    raise ValueError('duplicate observed donor')
                stage = int(round(cond[3] * 3))
                donors[donor] = (stage, split == 'heldout', float(expression[labels == donor].mean()))
    return donors


def evaluate(root, replay_path=None):
    rows = []
    source = root / 'runs/coverage_empf_confirm_20261120/scores'
    for fold in range(9):
        observed_rows = None
        for seed in range(2):
            score = json.loads((source / f'fold{fold}/seed{seed}/score.json').read_text())
            if (score['status'], score['fold'], score['seed']) != ('scored', fold, seed):
                raise ValueError('score disagrees with requested fold/seed')
            archive = score['readouts']['A' if (fold, seed) == (0, 0) else 'A_cli']
            path = root / archive['path']
            check_file(path, archive['sha256'])
            record = dict(fold=fold, seed=seed, device=archive['generation_device'],
                          archive=archive['path'], archive_sha256=archive['sha256'])
            rows.append(record)
            with np.load(path, allow_pickle=False) as z:
                if str(z['mode']) != READOUT:
                    raise ValueError('archive has an unexpected readout')
                genes = z['genes'].tolist()
                record['in_panel'] = GENE in genes
                if not record['in_panel']:
                    continue
                if observed_rows is None:
                    cache = root / f'runs/improve_20261109/caches/hvg2000/fold{fold}'
                    observed_rows = observed(cache, score['fit']['cache_anchor'])
                observed_meta = [observed_rows[d] for d in z['targets']]
                stage, heldout, expression = map(np.asarray, zip(*observed_meta))
                if (set(z['targets']) != set(observed_rows) or len(expression) != len(observed_rows)
                        or not np.array_equal(stage, z['stage']) or not np.array_equal(heldout, z['is_heldout'])):
                    raise ValueError('generated target metadata differs from observed donors')
                mean = z['mean_log'][:, :, genes.index(GENE)].mean(axis=1, dtype=np.float64)
                record.update(donors_by_stage=np.bincount(stage, minlength=4).tolist(),
                              generated=stage_summary([mean[stage == s].mean() for s in range(4)]),
                              observed=stage_summary([expression[stage == s].mean() for s in range(4)]))
    usable = [r for r in rows if r['in_panel']]
    summary = dict(fits=len(rows), fits_in_panel=len(usable),
                   positive_generated=sum(r['generated']['high_minus_not_ad'] > 0 for r in usable),
                   observed_peak_counts=dict(Counter(r['observed']['peak_stage'] for r in usable)),
                   generated_peak_counts=dict(Counter(r['generated']['peak_stage'] for r in usable)),
                   peak_matches=sum(r['generated']['peak_stage'] == r['observed']['peak_stage'] for r in usable))
    out = dict(gene=GENE, stage_order=C.STAGES, readout=READOUT, summary=summary, fits=rows)
    if replay_path:
        receipt = json.loads(replay_path.with_suffix('.receipt.json').read_text())
        check_file(replay_path, receipt['output_sha256'])
        score = json.loads((source / 'fold0/seed1/score.json').read_text())
        if (receipt['weights_sha256'] != score['fit']['weights_sha256'] or receipt['mode'] != READOUT
                or receipt['replicate'] != 0 or receipt['targets'] != 37
                or receipt['archive_check']['archive_sha256'] != score['readouts']['A_cli']['sha256']):
            raise ValueError('unexpected second-seed replay provenance')
        with np.load(replay_path, allow_pickle=False) as z:
            j = z['genes'].tolist().index(GENE)
            profile, cells = C.synthetic_stage_means(z['subtype_sums'][:, :, j:j+1], z['subtype_n'], z['stage'])
        out['within_subtype_fold0_seed1'] = dict(
            **stage_summary(profile[:, 0]), subtype_cells_by_stage=cells.tolist(),
            archive_check=receipt['archive_check'], replay_sha256=receipt['output_sha256'],
            source_sha256=receipt['source_sha256'], replicate=0, device=receipt['device'])
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--replay', type=Path, help='optional fold0/seed1 replicate-0 subtype replay')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.data_root, args.replay)
    C.write_json(args.out, result)
    print(json.dumps(result['summary']))

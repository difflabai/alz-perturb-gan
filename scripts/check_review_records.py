#!/usr/bin/env python3
"""Check historical application review records against this checkout (read-only).

Each located digest is OK (matches), STALE (differs), MISSING (a required
file is gone), or ABSENT (a local run/artifact is unavailable here).
--strict fails on STALE or MISSING. Malformed records are errors.
The public CLI reports the result as a non-fatal preflight warning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD_DIR = 'analysis/default_empf_20261117'
RECORDS = (f'{RECORD_DIR}/independent_application_review.json', f'{RECORD_DIR}/verification.json')
MANIFEST = f'{RECORD_DIR}/runtime_source_manifest.json'
# These fields have no sibling file path. Their locations come from the retained
# pilot and its scorer (analysis/improve_20261109/r5/architecture_score.py).
IMPLIED = {
    'runtime_source_manifest_sha256': MANIFEST,
    'config_sha256': 'configs/microglia_default.json',
    'selection_sha256': f'{RECORD_DIR}/selection.json',
    'selected_model_sha256': f'{RECORD_DIR}/selected_model.json',
    'runtime_parity.config_sha256': 'configs/microglia_default.json',
    'runtime_parity.source_manifest_sha256': MANIFEST,
    'runtime_parity.runtime_generation_receipt_copy_sha256':
        'runs/microglia_empf/verification/final_generated.receipt.json',
    'unchanged_score_fingerprint.score_code_sha256': 'analysis/improve_20261109/r5/architecture_score.py',
    'unchanged_score_fingerprint.interval_code_sha256': 'analysis/improve_20261109/r5/interval_metrics.py',
    'unchanged_score_fingerprint.generated_sha256': 'runs/microglia_empf/verification/final_generated.npz',
    'unchanged_score_fingerprint.cache_sha256': 'runs/improve_20261109/caches/hvg2000/fold0/manifest.json',
}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def bound_digests(record):
    """(json path, repository path, recorded sha256) for every file digest the record binds."""
    found = []

    def walk(node, where):
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            here = f'{where}.{key}' if where else key
            if key.startswith('reviewed_') and key.endswith('_sha256'):
                if not isinstance(value, dict) or not value:
                    raise ValueError(f'{here} must map reviewed files to SHA256 digests')
                found.extend((f'{here}.{name}', name, digest) for name, digest in value.items())
            elif here in IMPLIED:
                found.append((here, IMPLIED[here], value))
            elif key.endswith('_sha256'):
                stem = key[:-len('_sha256')]
                path = node.get(stem + '_path')
                if isinstance(path, str):
                    found.append((here, path, value))
            elif isinstance(value, dict):
                path = value.get('path') or value.get('local_path')
                if isinstance(path, str) and 'sha256' in value:
                    found.append((f'{here}.sha256', path, value['sha256']))
                walk(value, here)
    walk(record, '')
    if not found:
        raise ValueError('no file digests in review record')
    return found


def check(root=ROOT, records=RECORDS):
    """[{record, field, path, recorded, live, status}] for every bound digest of every record."""
    root = Path(root)
    rows = []
    for name in records:
        record = json.loads((root / name).read_text())
        seen = set()
        try:
            bindings = bound_digests(record)
        except ValueError as exc:
            raise ValueError(f'{name}: {exc}') from exc
        for field, path, recorded in bindings:
            if not _is_digest(recorded):
                raise ValueError(f'{name}: invalid SHA256 in {field}')
            if (path, recorded) in seen:
                continue
            seen.add((path, recorded))
            target = root / path
            live = _sha(target) if target.is_file() else None
            if live is not None:
                status = 'OK' if live == recorded else 'STALE'
            elif path.startswith(('runs/', 'artifacts/')):
                status = 'ABSENT'
            else:
                status = 'MISSING'
            rows.append({'record': name, 'field': field, 'path': path, 'recorded': recorded, 'live': live,
                         'status': status})
    return rows


def summary(rows):
    stale = sorted({row['path'] for row in rows if row['status'] == 'STALE'})
    missing = sorted({row['path'] for row in rows if row['status'] == 'MISSING'})
    return {'ok': not (stale or missing), 'checked': len(rows), 'stale': stale, 'missing': missing,
            'absent': sorted({row['path'] for row in rows if row['status'] == 'ABSENT'}),
            'note': 'reviewed files have changed or are missing from the checkout'
                    if stale or missing else 'every bound digest that is present matches'}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--json', action='store_true', help='print every row as JSON')
    p.add_argument('--strict', action='store_true', help='exit 1 for changed or missing required files')
    args = p.parse_args(argv)
    rows = check(args.root)
    result = summary(rows)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for row in rows:
            if row['status'] != 'OK':
                print(f"{row['status']:6} {row['path']}  ({row['record']}: {row['field']})")
        print(f"{result['checked']} bound digests; {len(result['stale'])} stale files, "
              f"{len(result['missing'])} missing, {len(result['absent'])} local artifacts absent here")
    return 1 if args.strict and not result['ok'] else 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        raise SystemExit(f'check_review_records: {exc}')

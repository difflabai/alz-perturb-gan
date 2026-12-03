#!/usr/bin/env python3
"""Train or generate with the owner-selected experimental EMPF default.

The root package is the older synthetic smoke study. This entry point routes
to the human-microglia runtime and its explicit configuration. --dry-run and
config work without raw cells, checkpoints, torch or the original environment.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
from alz_perturb_gan import microglia_fit  # noqa: E402
from alz_perturb_gan.microglia_output import RECOVERABLE, output_state, receipt_path  # noqa: E402

EXIT_CODES = """exit codes:
  0   done
  1   error (reason printed)
  2   usage error (bad arguments; without --force an existing output that is INCONSISTENT, ORPHAN_RECEIPT,
      UNRECEIPTED_NPZ or UNREADABLE; selected and trained fits both present under --fit-source auto)
  3   already done: the fit is complete and its output is COMMITTED (use --force to regenerate), or the
      runtime rolled an interrupted PROMOTING output forward to COMMITTED
  4   the fit is STRANDED (another source epoch) or DAMAGED, or the output's state file is damaged;
      the runtime prints how to recover
  An output left STAGING, STAGED or PROMOTING by an interrupted run is handed to the runtime without
  --force: it rolls STAGING/STAGED back (and generates) and PROMOTING forward (exit 3).
  75  busy: another process holds the fit or the output, or a refreeze holds the source-epoch lease"""
STUDY = ROOT / 'analysis/improve_20261109'
RUNTIME = ROOT / 'scripts/microglia_runtime.py'
REVIEW_CHECK = ROOT / 'scripts/check_review_records.py'
CONFIG = ROOT / 'configs/microglia_default.json'
RECIPE = ROOT / 'analysis/empf_comparison_20261117/resolved_recipes.json'
SOURCE_MANIFEST = ROOT / 'analysis/default_empf_20261117/runtime_source_manifest.json'
NATIVE_RELEASE = ROOT / 'artifacts/native-releases/particlegan-0.10.0/site-packages/particlegan'
# Exit codes of scripts/microglia_runtime.py (train and generate) and of this CLI (see EXIT_CODES).
EX_OK, EX_USAGE, ALREADY_DONE, EX_STRANDED, EX_BUSY = 0, 2, 3, 4, 75
# Output states (microglia_runtime.Out) left by an interrupted run: the runtime recovers them without --force.
RECOVERABLE_OUTPUT = tuple(state.name for state in RECOVERABLE)
TRAIN_ALREADY_DONE, TRAIN_DAMAGED, TRAIN_BUSY = ALREADY_DONE, EX_STRANDED, EX_BUSY


def recorded_fit_state(fit):
    """The state recorded in <fit>/fit_state.json (read-only): None when absent, 'UNREADABLE' when damaged."""
    try:
        snap = microglia_fit.read_fit_state(fit)
    except (OSError, ValueError):
        return 'UNREADABLE'
    return snap.state.name if snap is not None else None


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text())
    t, g, runtime = (cfg[k] for k in ('training', 'generation', 'runtime'))
    if cfg['schema_version'] != 1 or t['arm'] != 'pbulk' or t['panel'] != 'hvg2000' or t['updates'] != 20000:
        raise ValueError('configuration is not the validated pbulk/hvg2000/20000 development recipe')
    expected = {'particlegan_version': '0.10.0', 'recipe': 'empf', 'particles': 512, 'z_dim': 8,
                'batch_donors': 32, 'cells_per_bag': 128, 'generator_lr': .012, 'critic_lr': .018,
                'particle_lr': .03, 'reg_coeff': 1., 'reg_kappa': 1., 'prior_reg': .01, 'native_ema_decay': 0.,
                'reg_every': 1, 'lazy_k': 1, 'ebi_beta': 6., 'optimizer_smoothing': .001,
                'optimizer_dense_profile': 'newton_schulz_hybrid_v1', 'optimizer_svd_backend': 'batched',
                'training_precision': 'bf16_channels_last'}
    if any(t.get(k) != v for k, v in expected.items()):
        raise ValueError('configuration metadata differs from the pinned trainer recipe')
    if g['generated_donors_per_target'] != 32 or g['cells_per_generated_donor'] != 256:
        raise ValueError('the evaluated generation contract is M=32, K=256')
    if g['mode'] not in ('biascal@stagehalf', 'cellshape@0.5:biascal:stagehalf'):
        raise ValueError('generation mode is outside the documented default-selection pass')
    if g.get('generation_stream_namespace') != [20261114, 6]:
        raise ValueError('generation streams differ from the evaluated EMPF pilot')
    if runtime['threads'] != 3 or not 0 < runtime['gpu_memory_fraction'] <= .04:
        raise ValueError('configuration exceeds the shared-machine resource limits')
    if cfg['data']['external_donors'] or cfg['data']['sealed_evaluation_donors']:
        raise ValueError('the default uses development donors only')
    return cfg


def cache_path(cfg, fold):
    return ROOT / 'runs/improve_20261109/caches' / cfg['training']['panel'] / f'fold{fold}'


def resolve_profile(cfg, name):
    """Choose an explicit read-out independently of the committed default.

    Keep the original profile-RMSE reference available if a distribution
    read-out later passes its prospective promotion rule.
    """
    if name == 'default':
        return cfg
    profiles = {**cfg.get('experimental_profiles', {}), **cfg.get('reference_profiles', {})}
    profile = profiles[name]
    resolved = copy.deepcopy(cfg)
    resolved['name'] += '-' + name
    resolved['generation']['mode'] = profile['mode']
    resolved['generation']['calibration'] = profile['calibration']
    resolved['status'] = profile['status']
    resolved['evidence'] = profile.get('evidence', cfg['evidence'])
    return resolved


def generation_command(cfg, fit, cache, out, device, memory, seed=0, profile='default', force=False):
    mode = cfg['generation']['mode']
    cmd = [sys.executable, '-B', str(RUNTIME), 'generate', '--fit', str(fit), '--cache', str(cache),
           '--mode', mode, '--profile', profile, '--out', str(out), '--device', device,
           '--threads', str(cfg['runtime']['threads']), '--seed', str(seed)]
    if device == 'cuda':
        cmd += ['--gpu-mem-fraction', str(memory)]
    if force:
        cmd.append('--force')
    return cmd


def output_matches_request(out, fit, mode, device):
    """A committed NPZ may have been produced for a different request at the same explicit path."""
    receipt = json.loads(receipt_path(out).read_text())
    if receipt.get('mode') != mode or receipt.get('generation_device', device) != device:
        return False
    if 'fit_receipt_sha256' in receipt:
        return receipt['fit_receipt_sha256'] == hashlib.sha256((fit / 'fit_receipt.json').read_bytes()).hexdigest()
    return receipt.get('fit') == str(fit.resolve())


def choose_fit(cfg, command, fold, seed, explicit=None, source='auto'):
    """Return (fit, source). The retained selected fit and newly trained fits never share a path.

    Under auto at the selected fold/seed, generate refuses to guess when a trained fit (final.pt) exists
    beside the retained selected fit: --fit-source selected or trained is then required.
    """
    t, runtime = cfg['training'], cfg['runtime']
    trained = ROOT / runtime['fit_output_root'] / t['arm'] / t['panel'] / f'fold{fold}/seed{seed}'
    if explicit is not None:
        return Path(explicit).resolve(), 'explicit'
    is_selected = (fold, seed) == (runtime['selected_fold'], runtime['selected_seed'])
    if source == 'selected' and not is_selected:
        raise ValueError(f"the selected fit is fold{runtime['selected_fold']}/seed{runtime['selected_seed']}")
    if command == 'generate' and is_selected and source == 'auto' and (trained / 'final.pt').exists():
        raise ValueError(f'both the retained selected fit and a trained fit ({trained}) exist for '
                         f'fold{fold}/seed{seed}; choose one with --fit-source selected or --fit-source trained')
    if command == 'generate' and is_selected and source in ('auto', 'selected'):
        return ROOT / runtime['selected_fit'], 'selected'
    return trained, 'trained'


def explicit_namespace(fit):
    """sha12 of the absolute fit path: explicit fits never share an output directory."""
    return hashlib.sha256(str(Path(fit).resolve()).encode()).hexdigest()[:12]


def default_out(cfg, fold, seed, fit_source, fit=None):
    """Default output path. Selected and trained fits keep their #19 paths; an explicit --fit without --out
    goes to generated/explicit/<sha12(abs fit path)>/fold{f}/seed{s}/."""
    root = ROOT / cfg['runtime']['generation_output_root']
    if fit_source == 'selected':
        root = root / 'selected'
    elif fit_source == 'explicit':
        if fit is None:
            raise ValueError('an explicit fit needs its path to name its output namespace')
        root = root / 'explicit' / explicit_namespace(fit)
    return root / f'fold{fold}/seed{seed}' / f"generated_{cfg['generation']['mode']}.npz"


def review_status():
    """check_review_records.py as a non-fatal warning (it never mutates the records)."""
    try:
        spec = importlib.util.spec_from_file_location('check_review_records', REVIEW_CHECK)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.summary(module.check(ROOT))
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}


def source_status():
    try:
        manifest = json.loads(SOURCE_MANIFEST.read_text())
    except (OSError, ValueError) as exc:
        return {'ok': False, 'error': str(exc)}
    bad = []
    for name, digest in manifest['sources'].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    return {'ok': not bad, 'sources': len(manifest['sources']), 'missing_or_changed': len(bad),
            'first_missing_or_changed': bad[:5]}


def fit_readiness(cfg, fit, fold, seed):
    try:
        check_usable_fit(fit, cfg, fold, seed)
    except FileNotFoundError:
        return 'absent or incomplete'
    except (ValueError, KeyError, OSError) as exc:
        return f'not usable: {exc}'
    return 'complete'


def preflight(cache, fit, out, readiness):
    """Non-fatal readiness report for --dry-run."""
    return {'cache': (cache / 'manifest.json').exists(), 'fit': readiness, 'fit_state': recorded_fit_state(fit),
            'output_exists': [str(x) for x in (out, receipt_path(out)) if x.exists()],
            'output_state': output_state(out),
            'native_release': NATIVE_RELEASE.is_dir(), 'torch': importlib.util.find_spec('torch') is not None,
            'sources': source_status(), 'review_records': review_status()}


def required_fit_record(path):
    record = microglia_fit.read_record(path)
    if record is None:
        raise FileNotFoundError(path)
    return record


def check_usable_fit(fit, cfg, fold, seed):
    """Read-only readiness check before the CLI skips runtime training or generation."""
    microglia_fit.require_audited(fit)
    check_fit(fit, cfg, fold, seed)
    weights = microglia_fit.check_weights(fit, required_fit_record(Path(fit) / 'fit_receipt.json'))
    microglia_fit.check_selected_fit(fit, ROOT / cfg['runtime']['selected_fit'],
                                    SOURCE_MANIFEST.with_name('selected_model.json'), weights)


def check_fit(fit, cfg, fold, seed):
    fit = Path(fit)
    saved = required_fit_record(fit / 'config.json')
    expected = {'arm': cfg['training']['arm'], 'panel': cfg['training']['panel'],
                'updates': cfg['training']['updates'], 'fold': fold, 'seed': seed,
                'particlegan_version': '0.10.0', 'native_recipe': 'empf', 'batch': [32, 128],
                'flags': ['pbulk'], 'critic_features': 2150}
    if any(saved.get(k) != v for k, v in expected.items()) or not saved.get('protocol_split'):
        raise ValueError('fit does not match the default recipe, fold, seed and development split')
    spec = json.loads(RECIPE.read_text())['native']
    if saved.get('recipe') != spec['recipe'] or saved.get('hyperparameters') != spec['hyperparameters']:
        raise ValueError('fit contains a different native EMPF recipe or hyperparameters')
    receipt = required_fit_record(fit / 'fit_receipt.json')
    audit = required_fit_record(fit / 'no_skip_audit.json')
    if receipt.get('status') not in microglia_fit.TRAINER_RECEIPT_STATUSES:
        raise ValueError('fit has no completed training receipt')
    if receipt.get('completed_updates') != 20000 or receipt.get('endpoint') != 20000 or receipt.get('snapshots_missing'):
        raise ValueError('fit has not completed the full20000-update endpoint')
    if any(audit.get(k) != 20000 for k in ('penalty_calls', 'observed_steps', 'completed_updates')) or audit.get('lazy_k') != 1:
        raise ValueError('fit does not verify regularization at every update')
    if audit.get('status') != 'passed_actual_full_EMPF_no_skips':
        raise ValueError('fit has no passing no-skip audit')
    if audit.get('final_checkpoint_sha256') != receipt.get('final_SHA256'):
        raise ValueError('regularizer audit is for a different final checkpoint')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, epilog=EXIT_CODES,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['config', 'train', 'generate'], nargs='?', default='config')
    p.add_argument('--fold', type=int, choices=range(9), default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fit', type=Path, help='existing compatible fit; otherwise use the default fit output root. '
                   'Without --out it generates into generated/explicit/<sha12 of the fit path>/fold{f}/seed{s}/')
    p.add_argument('--out', type=Path, help='generation NPZ output; original fit folders are never modified')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--profile', choices=['default', 'count-shape', 'profile-rmse', 'quarter-contraction'], default='default',
                   help='choose the committed default or an explicit distribution/profile-RMSE read-out')
    p.add_argument('--fit-source', choices=['auto', 'selected', 'trained'], default='auto',
                   help='generate: auto uses the retained selected fit at its fold/seed and a trained fit elsewhere; '
                        'when both exist at the selected fold/seed, choose one explicitly')
    p.add_argument('--gpu-mem-fraction', type=float, default=None)
    p.add_argument('--force', action='store_true', help='replace an existing generation output and its receipt')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    cfg = resolve_profile(load_config(), args.profile)
    if args.command == 'config':
        print(json.dumps(cfg, indent=2))
        return 0
    if args.seed < 0:
        p.error('--seed must be nonnegative')
    memory = cfg['runtime']['gpu_memory_fraction'] if args.gpu_mem_fraction is None else args.gpu_mem_fraction
    if not 0 < memory <= cfg['runtime']['gpu_memory_fraction']:
        p.error('--gpu-mem-fraction must be positive and no larger than the committed cap')
    if args.command == 'train' and (args.fit is not None or args.fit_source != 'auto'):
        p.error('--fit/--fit-source are for generate; train always uses the default fit output root')
    if args.fit is not None and args.fit_source != 'auto':
        p.error('give either --fit or --fit-source')
    t = cfg['training']
    cache = cache_path(cfg, args.fold)
    try:
        fit, fit_source = choose_fit(cfg, args.command, args.fold, args.seed, args.fit, args.fit_source)
    except ValueError as exc:
        p.error(str(exc))
    out = args.out.resolve() if args.out else default_out(cfg, args.fold, args.seed, fit_source, fit)
    if out.suffix != '.npz':
        p.error('--out must end in .npz')
    if out.parent == fit or fit in out.parents:
        p.error('--out must be outside the fit directory')
    plan = {'config': str(CONFIG), 'recipe': cfg['name'], 'profile': args.profile,
            'fit': str(fit), 'fit_source': fit_source, 'out': str(out)}
    if fit_source == 'explicit' and not args.out:
        legacy = default_out(cfg, args.fold, args.seed, 'trained')  # where #19 wrote explicit fits' output
        if output_state(legacy) != 'NONE':
            plan['legacy_output'] = (f'{legacy} exists from an earlier explicit --fit run that shared the trained '
                                     f'path; it is not moved (pass --out {legacy} to use it)')
    trained, _ = choose_fit(cfg, 'train', args.fold, args.seed)
    if fit_source == 'selected' and (trained / 'final.pt').exists():
        plan['notice'] = f'using the retained selected fit; a trained fit also exists at {trained} (--fit-source trained)'
    commands = []
    # An audit can reach disk before its state transition. Only a fully verified fit
    # may skip training. The runtime reconciles or diagnoses every other fit.
    readiness = fit_readiness(cfg, fit, args.fold, args.seed) if args.command == 'train' or args.dry_run else None
    train_needed = args.command == 'train' and readiness != 'complete'
    if train_needed:
        cmd = [sys.executable, '-B', str(RUNTIME), 'train', '--cache', str(cache), '--arm', t['arm'],
               '--seed', str(args.seed), '--updates', str(t['updates']), '--out-root',
               str(ROOT / cfg['runtime']['fit_output_root']), '--device', args.device,
               '--threads', str(cfg['runtime']['threads'])]
        if args.device == 'cuda':
            cmd += ['--gpu-mem-fraction', str(memory)]
        commands.append(cmd)
    commands.append(generation_command(cfg, fit, cache, out, args.device, memory, args.seed,
                                       args.profile, args.force))
    if args.command == 'train' and not train_needed:
        plan['training'] = 'skipped: fit is complete and audited'
    plan['commands'] = commands
    if args.dry_run:
        plan['preflight'] = preflight(cache, fit, out, readiness)
        print(json.dumps(plan, indent=2))
        return 0
    # The output check follows the fit check: a complete fit whose output is a COMMITTED pair is done (3);
    # any other existing output is a usage error (2) before any subprocess starts.
    # An output an interrupted run left STAGING/STAGED/PROMOTING goes to the runtime without --force, which
    # rolls it back (and generates) or forward (exit 3); --force would discard a complete roll-forward.
    state = output_state(out)
    # A previous output may survive a damaged fit, or an audit whose final state write
    # was interrupted. Let train diagnose or reconcile it before generate checks the pair.
    reconcile_fit = (train_needed and state == 'COMMITTED' and
                     recorded_fit_state(fit) in ('RECEIPTED', 'AUDITED', 'DAMAGED', 'STRANDED', 'UNREADABLE'))
    if state != 'NONE' and state not in RECOVERABLE_OUTPUT and not args.force and not reconcile_fit:
        if state == 'COMMITTED' and not train_needed:
            if args.command == 'generate':
                check_usable_fit(fit, cfg, args.fold, args.seed)
            if not output_matches_request(out, fit, cfg['generation']['mode'], args.device):
                p.error(f'{out} is COMMITTED for a different or unidentified fit, mode or device; '
                        'choose another --out or use --force to regenerate')
            print(f'microglia: {out} is already generated (COMMITTED) from the complete fit {fit}; '
                  f'use --force to regenerate (exit {ALREADY_DONE})', flush=True)
            return ALREADY_DONE
        existing = [str(x) for x in (out, receipt_path(out)) if x.exists()]
        what = ', '.join(existing) if existing else f'no output files; {out.stem}.state.json records it'
        if state == 'UNREADABLE':
            p.error(f'the state file of generation output {out} is damaged ({what}); inspect it, then run '
                    f'scripts/microglia_runtime.py generate --readopt for this output')
        p.error(f'generation output exists ({state}): {what}; use --force to replace it or choose --out')
    if state in RECOVERABLE_OUTPUT:
        plan['recovery'] = (f'output {out} was {state} when its run stopped; the runtime rolls it '
                            + ('forward' if state == 'PROMOTING' else 'back'))
    if not (cache / 'manifest.json').exists():
        p.error(f'missing development cache {cache}; see analysis/improve_20261109/README.md')
    print(f'microglia: fit {fit} ({fit_source}); output {out}', flush=True)
    for key in ('notice', 'legacy_output', 'recovery'):
        if key in plan:
            print(f'microglia: {plan[key]}', flush=True)
    if args.command == 'train' and not train_needed:
        print('microglia: fit is complete and audited; generating only', flush=True)
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS='3', OPENBLAS_NUM_THREADS='3', MKL_NUM_THREADS='3', PYTHONDONTWRITEBYTECODE='1')
    if args.device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
    elif not env.get('CUDA_VISIBLE_DEVICES'):
        p.error('set CUDA_VISIBLE_DEVICES explicitly to a shared GPU before using --device cuda')
    if train_needed:
        cmd = commands.pop(0)
        rc = subprocess.run(cmd, env=env).returncode
        if rc == EX_BUSY:
            print(f'microglia: fit {fit} is busy (another process is training it, or a refreeze holds the '
                  'source epoch); rerun when it has finished', file=sys.stderr, flush=True)
            return EX_BUSY
        if rc == EX_STRANDED:
            print(f'microglia: fit {fit} is STRANDED or DAMAGED (see the runtime message above for the recovery '
                  'commands: --audit-under-epoch from its epoch, --adopt-epoch, or --repair)', file=sys.stderr, flush=True)
            return EX_STRANDED
        if rc not in (0, ALREADY_DONE):
            raise subprocess.CalledProcessError(rc, cmd)
    check_fit(fit, cfg, args.fold, args.seed)
    rc = subprocess.run(commands[0], env=env).returncode
    if rc == EX_BUSY:
        print(f'microglia: output {out} is busy: another process is generating it', file=sys.stderr, flush=True)
    elif rc == ALREADY_DONE:
        print(f'microglia: {out} is COMMITTED (already generated, or an interrupted run rolled forward)', flush=True)
    elif rc not in (0, ALREADY_DONE, EX_STRANDED):
        raise subprocess.CalledProcessError(rc, commands[0])
    return rc


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'microglia: {exc}')

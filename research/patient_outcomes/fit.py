"""Fit or replay one frozen ALZ Unified v17 model using development trials only."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from particlegan.priors import NormalNoiseManipulator

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_watch.alztest.harness import ConditionalPGAN, TrainingSettings, seeded_cpu_rng

ROOT = Path(__file__).resolve().parent
TRANSPORT = {'primary': (0.35, 6.0), 'challenger': (0.45, 7.5)}
RATES = {'generator': 0.014, 'critic': 0.021, 'particles': 0.0406}


def rates(model):
    result = {}
    for name, module, optimizer in [('generator', model.G, model.trainer.opt_g),
                                    ('critic', model.D, model.trainer.opt_d),
                                    ('particles', model.prior, model.trainer.opt_g)]:
        params = {id(p) for p in module.parameters() if p.requires_grad}
        found = {g['lr'] for g in optimizer.param_groups if any(id(p) in params for p in g['params'])}
        if len(found) != 1 or not np.isclose(next(iter(found)), RATES[name], rtol=1e-9):
            raise ValueError(f'unexpected optimizer rate for {name}: {found}')
        result[name] = found.pop()
    return result


def forecasts(model, classes, center, scale, seed):
    noise, = [m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)]
    if noise.sigma != 0.15:
        raise ValueError('unexpected training jitter')
    noise.sigma = 0.25
    try:
        draws = {name: (model.sample(k, 512, seed=8003 + seed).ravel() * scale + center)
                 for k, name in enumerate(classes)}
    finally:
        noise.sigma = 0.15
    if not all(np.isfinite(v).all() for v in draws.values()):
        raise ValueError('non-finite forecast')
    return {k: float(np.median(v)) for k, v in draws.items()}


def run(variant, seed, replay):
    if version('particlegan') != '0.16.2':
        raise RuntimeError('requires pinned ParticleGAN 0.16.2')
    torch.set_num_threads(1)
    training_file = ROOT/'development.csv'
    data = pd.read_csv(training_file)
    grouped = data.groupby(['study', 'condition'], as_index=False).effect.mean()
    studies = grouped.groupby('study').effect.mean()
    center, scale = float(studies.median()), float(studies.std(ddof=0))
    counts = grouped.groupby('condition').size()
    classes = sorted(counts[counts >= 2].index)
    grouped = grouped[grouped.condition.isin(classes)]
    inputs = ((grouped.effect.to_numpy() - center) / scale).reshape(-1, 1)
    labels = np.array([classes.index(c) for c in grouped.condition])
    eps, rho = TRANSPORT[variant]
    settings = TrainingSettings(d_lr_mult=1.5, prior_lr_mult=2.9, prior_sigma=0.15,
                                prior_reg=0.02, rhbi_eps=eps, rhbi_rho=rho)
    directory = ROOT/'fits'
    directory.mkdir(exist_ok=True)
    stem = directory/f'{variant}-{seed}'
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(1, len(classes), seed, recipe_name='unified_v17',
                                learning_rate=0.014, settings=settings)
        metadata = {'recipe':'unified_v17', 'release':version('particlegan'), 'torch':str(torch.__version__),
                    'numpy':np.__version__, 'seed':seed, 'epsilon':eps, 'rho':rho, 'center':center,
                    'scale':scale, 'conditions':classes, 'fit_studies_by_condition':counts.to_dict(),
                    'development_sha256':hashlib.sha256(training_file.read_bytes()).hexdigest(),
                    'initial_rates':rates(model), 'training_curve':{}}
        modules = {'generator':model.G, 'critic':model.D, 'prior':model.prior}
        if replay:
            state = torch.load(stem.with_suffix('.pt'), map_location='cpu', weights_only=True)
            for name, module in modules.items():
                module.load_state_dict(state[name])
            prior_run = json.loads(stem.with_suffix('.json').read_text())
            if prior_run['development_sha256'] != metadata['development_sha256']:
                raise ValueError('development data changed')
            if forecasts(model, classes, center, scale, seed) != prior_run['forecast']:
                raise ValueError('checkpoint forecasts changed')
            return
        def record(step):
            if step in (300, 1000, 3000):
                predictions = forecasts(model, classes, center, scale, seed)
                errors = (grouped.condition.map(predictions) - grouped.effect).abs()
                metadata['training_curve'][step] = float(errors.groupby(grouped.study).mean().mean())

        model.fit(inputs, labels, 3000, min_condition_rows=2, after_step=record)
        metadata['updates'] = model.trainer.completed_steps
        assert metadata['updates'] == 3000
        metadata['final_rates'] = rates(model)
        metadata['forecast'] = forecasts(model, classes, center, scale, seed)
        torch.save({name:module.state_dict() for name, module in modules.items()}, stem.with_suffix('.pt'))
        stem.with_suffix('.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=TRANSPORT)
    parser.add_argument('seed', type=int, choices=[22, 251])
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    run(args.variant, args.seed, args.replay)

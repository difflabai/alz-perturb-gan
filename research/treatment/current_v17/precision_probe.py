"""Replay an observed v21 failure and test the same input in two precisions."""

import argparse
from pathlib import Path

import numpy as np
import particlegan
import torch

import iteration_fit as fit
from iteration_fit import data, it
from iteration_scope import require_local
from three_base import HERE, save, stamp

require_local(fit, data, it)
# Installed release, before the diagnostic change.
PRIOR = Path(particlegan.__file__).parent / "_unified_v21/prior.py"
STATUS = HERE / "numerics/failures.json"


def compare(w):
    if (
        w.dtype != torch.float32
        or w.shape != (64, 16, 16)
        or not torch.isfinite(w).all()
    ):
        raise ValueError("Unexpected failure inputs")
    out = {}
    for dtype in [torch.float32, torch.float64]:
        a = w.detach().to(dtype)
        g = torch.bmm(a, a.transpose(-2, -1))
        g = (g + g.mT) * 0.5
        q = g + torch.eye(g.shape[-1], dtype=dtype).unsqueeze(0) * 0.001
        _, info = torch.linalg.cholesky_ex(q)
        off = (q - g).diagonal(dim1=-1, dim2=-2)
        out[str(dtype)] = {
            "failed_rows": info.nonzero(as_tuple=True)[0].tolist(),
            "entries": off.numel(),
            "max_diagonal": float(g.diagonal(dim1=-1, dim2=-2).max()),
            "min_addition": float(off.min()),
            "lost": int((off == 0).sum()),
        }
    return out


def inspect_failure(a, seed, rec):
    pg = it.first.w.pg
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    real = torch.tensor(a, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = pg.trainer(seed, rec["arm"])
        rng = pg.stream(seed + 11)
        previous = {v["step"]: v["raw"] for v in rec["steps"]}
        for step in range(rec["failed_at"] + 1):
            if step:
                ix = torch.randint(len(a), (model.recipe.batch_size,), generator=rng)
                try:
                    model.step(real.index_select(0, ix))
                except torch.linalg.LinAlgError as exc:
                    if step != rec["failed_at"]:
                        raise ValueError("Failed on a different update") from exc
                    block = exc.__traceback__
                    while block:
                        frame = block.tb_frame
                        if (
                            frame.f_code.co_name == "_whitened_burg_pullback_v21"
                            and Path(frame.f_code.co_filename).resolve()
                            == PRIOR.resolve()
                        ):
                            return compare(frame.f_locals["whitened"])
                        block = block.tb_next
                    raise
            if step in pg.STEPS:
                with torch.no_grad():
                    raw = (
                        model.sample(len(a), generator=pg.stream(seed + 12))
                        .numpy()
                        .astype(float)
                    )
                if not np.array_equal(previous[step], raw):
                    raise ValueError("Checkpoint before error did not match")
    raise ValueError("Could not reproduce the failure")


def run(only, check):
    if (
        stamp(PRIOR)
        != "eaaa2e690272de690603a57d73e03d9041ccefdaa71f9a7ed38ad9b3d6654a83"
    ):
        raise ValueError("Install unmodified ParticleGAN 0.19.0")
    t, study, _, labels = data.frozen()
    records = []
    for k in only or range(4):
        for job in data.jobs(k):
            _, f, sh = job
            path = fit.file(*job)
            archive = it.read(path)
            if all(v["status"] == "completed" for v in archive["runs"].values()):
                continue
            tr, te = study.split(k, f)
            g, fam = study.group[tr], study.family[tr]
            v = labels[tr]
            if sh:
                v = data.scramble(g, v, k)
            x, _, _ = fit.cf.load_scores(k, f, sh, tr, te, t)

            def probe(key, examples, seed, archive=archive, path=path):
                rec, raw = it.run_fit(examples, seed, archive["runs"][key])
                if rec["status"] == "LinAlgError":
                    a = inspect_failure(examples, seed, rec)
                    row = {
                        "draws": path.name,
                        "source": stamp(path),
                        "slot": key,
                        "step": rec["failed_at"],
                        "example_hash": rec["example_hash"],
                        "distinct": len(np.unique(examples, axis=0)),
                        "rank": int(np.linalg.matrix_rank(examples)),
                        **a,
                    }
                    records.append(row)
                    print(
                        path.name,
                        key,
                        row["step"],
                        a["torch.float32"]["lost"],
                        a["torch.float64"]["failed_rows"],
                        flush=True,
                    )
                elif raw is None:
                    raise ValueError("A different type of failure")
                return rec, raw

            it.optimize(x, g, fam, v[:, 0], probe)
    if not only:
        save(STATUS, {"prior": stamp(PRIOR), "failures": records}, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+", choices=range(4))
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))

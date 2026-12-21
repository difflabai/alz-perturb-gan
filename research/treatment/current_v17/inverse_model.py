"""Independent CPU reader for the three published DrugReflector research checkpoints.

No weights or third-party model source are distributed with this script.
See INVERSE_PLAN.md for the reference implementation and use conditions.
"""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from iteration_scope import local_imports, require_local

with local_imports():
    import calibration_core as a
    from calibration_core import HERE, D
require_local(a)

P = HERE / "inverse"
HASHES = (
    "f69fd9500f503f983b2cdb291fe3f96047f967abef90379cdc361d1477c80894",
    "7ae907fd95c548d6e2570aa88c53854c76302070b63e5b57c84be7ccae26f10a",
    "4ac8f179d3bc7c5edacbb8c1baaf0f6df6462bd3daece3b7210ba263720b68bb",
)
CATALOGUE = Path(os.environ["LUNG"]) / "research/treatment/lincs/catalogue.py"
EXPECTED = {
    "copd": (438, 438, 51, 11, 575),
    "osteo": (31, 24, 95, 1, 258),
    "alz": (750, 748, 80, 14, 199),
}
ARCH = {
    "input_dim": 978,
    "output_dim": 9597,
    "hidden_dims": [1024, 2048],
    "dropout_p": 0.64,
    "batch_norm": True,
    "final_layer_bias": True,
    "order": "bn-act-drop",
}
PLAN = {
    "osteo": "acd15e5d8aeedd11d3eb21ff4526431afa160377",
    "alz": "0064559a6e92a08297f6a194afe810e92804544a",
    "copd": "b5a2591caab41ce6bfaaf591739d390544752033",
}[D]


def norm_rows(data):
    """Scale without centering. Passing zero through gives an intercept control."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Incomplete RNA")
    maximum = np.max(np.abs(x), axis=1)
    x = x / np.where(maximum > 0, maximum, 1)[:, None]
    # No shift of the origin. For an extremely sparse row unit SD may be impossible.
    lo = np.zeros(len(x))
    hi = np.ones(len(x)) * 2
    for _ in range(56):
        mid = (lo + hi) / 2
        scale = np.clip(x / mid[:, None], -2, 2).std(axis=1)
        lo = np.where(scale >= 1, mid, lo)
        hi = np.where(scale >= 1, hi, mid)
    answer = np.clip(x / hi[:, None], -2, 2)
    missed = ~np.isclose(answer.std(axis=1), 1, atol=1e-9, rtol=0)
    answer[missed] = 2 * np.sign(x[missed])
    return answer, missed


def symbols(genes):
    s = pd.Index(genes)
    if s.hasnans:
        raise ValueError("Missing gene")
    return (
        s.str.upper()
        .str.replace(r"^ENSG\d+\.", "", regex=True)
        .str.replace("_AT$", "", regex=True)
        .str.replace(r"\..*$", "", regex=True)
        .str.replace(r"[^A-Z0-9\-]", "", regex=True)
    )


def ordered(x, genes, landmarks):
    common = symbols(genes)
    y = np.asarray(x, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != len(common) or not np.isfinite(y).all():
        raise ValueError("Unmatched rows")
    keep = ~(common.duplicated(keep=False) | (common == ""))
    shared = common[keep]
    z, bad = norm_rows(y[:, keep])
    take = shared.get_indexer(landmarks)
    good = take >= 0
    if good.sum() < len(take) / 2:
        raise ValueError(f"Not enough landmarks ({good.sum()})")
    m = np.zeros((len(z), len(take)), dtype=np.float32)
    m[:, good] = z[:, take[good]]
    return m, {
        "genes": len(common),
        "unused": int((~keep).sum()),
        "matched": int(good.sum()),
        "unresolved": int(bad.sum()),
        "rows": len(m),
        "inputs": a.digest(m),
    }


def forward(weights, x):
    for index in range(2):
        base = f"model.encoder.{index}."
        x = F.linear(x, weights[base + "0.weight"], weights[base + "0.bias"])
        block = base + "1.0."
        mean, var, w, b = (
            weights[block + k]
            for k in ("running_mean", "running_var", "weight", "bias")
        )
        x = torch.relu(F.batch_norm(x, mean, var, w, b, training=False))
    return F.linear(
        x, weights["model.final_layer.weight"], weights["model.final_layer.bias"]
    )


def metadata(names):
    # Always use the pinned parser for the three projects.
    with local_imports():
        sys.path.insert(0, str(CATALOGUE.parent))
        import catalogue
    if Path(catalogue.__file__).resolve() != CATALOGUE.resolve():
        raise ValueError("Wrong compound catalogue")
    lib = catalogue.library()
    lib = lib.loc[lib.pert_id.isin(names)].copy()
    if len(lib) != 9238 or lib.key.nunique() != 9196 or not lib.pert_id.is_unique:
        raise ValueError("Different catalogue")
    return lib.reset_index(drop=True)


class Retrieval:
    def __init__(self, folder):
        torch.set_num_threads(1)
        self.models = []
        folder = Path(folder)
        for i, h in enumerate(HASHES):
            with (folder / f"model_fold_{i}.pt").open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != h:
                    raise ValueError("Incorrect research checkpoint")
                f.seek(0)
                model = torch.load(f, weights_only=True, map_location="cpu")
            cfg = model["params_init"]["model_init_params"]["torch_init_params"]
            dims = model["dimensions"]
            genes, drugs = map(pd.Index, (dims["input_names"], dims["output_names"]))
            if (
                cfg != ARCH
                or (len(genes), len(drugs)) != (978, 9597)
                or not genes.is_unique
                or not drugs.is_unique
                or (
                    i and (not self.genes.equals(genes) or not self.drugs.equals(drugs))
                )
            ):
                raise ValueError("Wrong architecture, genes or output order")
            self.genes = genes
            self.drugs = drugs
            self.models.append(model["model_state_dict"])
        self.meta = metadata(self.drugs)
        self.groups = self.meta.groupby("key", sort=True).pert_id.agg(tuple)
        self.audit = {}

    @torch.inference_mode()
    def raw(self, m):
        x = torch.as_tensor(m, dtype=torch.float32, device="cpu")
        z = torch.stack([forward(w, x) for w in self.models]).mean(axis=0).numpy()
        if not np.isfinite(z).all():
            raise ValueError("Invalid scores")
        return z

    def predict(self, x, genes, wants, tag):
        if tag in self.audit:
            raise ValueError("Duplicate inference tag")
        m, check = ordered(x, genes, self.genes)
        self.audit[tag] = check
        keys = pd.Index(wants, name="key").drop_duplicates()
        if len(keys) < 1 or len(keys.difference(self.groups.index)):
            raise ValueError("Unknown compound")
        # One vote per parent, including when it has multiple experimental identifiers.
        joined = self.meta[self.meta.key.isin(keys)]
        ix = self.drugs.get_indexer(joined.pert_id)
        if np.any(ix < 0):
            raise ValueError("Unknown experimental identifier")
        logits = self.raw(m)[:, ix]
        rows = pd.DataFrame(logits.T.astype(float), index=joined.key)
        return rows.groupby(level=0).mean().loc[keys].to_numpy().T

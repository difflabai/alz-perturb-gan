"""ChemBERTa 77M MTR and three frozen tau/viability regressors, with a fingerprint control."""

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from tokenizers import Tokenizer
from transformers import RobertaConfig, RobertaModel

from cohort import HERE, cache

# isort: off
from resources import sha
# isort: on

DRUG_SCREEN = Path(os.environ["NEURON"]) / "paper_watch/drug_screen"
sys.path.insert(0, str(DRUG_SCREEN))
from structures import FINGERPRINT, parent_structure

TRAINED = "0782dff74c917d5c78954378f7dd5eaa80399030b0c0c09202f195cf3dec9c7e"
SEEDS = (17, 39, 73)
LEX = re.compile(r"\[[^\]]+\]|Br|Cl|>>|%\d\d|.")


@lru_cache(maxsize=1)
def roberta():
    p = cache() / "model"
    expected = {
        x.split()[1]: x.split()[0]
        for x in (HERE / "sources.sha256").read_text().splitlines()
    }
    for f in ["vocab.json", "tokenizer.json", "pytorch_model.bin", "config.json"]:
        if sha(p / f) != expected["model/" + f]:
            raise ValueError("Changed chemical model")
    vocab = json.loads((p / "vocab.json").read_text())
    raw = Tokenizer.from_file(str(p / "tokenizer.json"))
    config = RobertaConfig.from_json_file(str(p / "config.json"))
    net = RobertaModel(config, add_pooling_layer=False)
    weights = torch.load(p / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state = {
        k[8:]: v
        for k, v in weights.items()
        if k.startswith("roberta.") and k != "roberta.embeddings.position_ids"
    }
    net.load_state_dict(state, strict=True)
    return net.eval(), vocab, raw


def tokenize(s, vocab):
    # Never silently drop atoms such as the l in Cl or stereochemistry in [C@@H].
    words = LEX.findall(s)
    if "".join(words) != s or not words:
        raise ValueError("SMILES split")
    return [
        vocab["[CLS]"],
        *(vocab.get(w, vocab["[UNK]"]) for w in words),
        vocab["[SEP]"],
    ]


def trained(fp):
    f = DRUG_SCREEN / "results/network.npz"
    if sha(f) != TRAINED:
        raise ValueError("Unexpected tau/viability checkpoint")
    # Same Linear -> ReLU blocks as train.network in eval mode. Stop before the readout.
    hidden = []
    scores = []
    with np.load(f, allow_pickle=False) as saved:
        for seed in SEEDS:
            x = torch.from_numpy(fp.astype(np.float32))
            for i in (0, 3, 6):
                block = f"{seed}/{i}."
                x = torch.nn.functional.linear(
                    x,
                    torch.from_numpy(saved[block + "weight"]),
                    torch.from_numpy(saved[block + "bias"]),
                )
                if i != 6:
                    x = x.relu()
                    if i == 3:
                        hidden.append(x.numpy())
            scores.append(x.numpy() * saved["scale"] + saved["center"])
    return np.stack(hidden), np.mean(scores, axis=0)


@torch.inference_mode()
def features(frame):
    torch.set_num_threads(1)
    net, v, raw = roberta()
    train = set(
        pd.read_csv(
            DRUG_SCREEN / "results/held_out_predictions.csv",
            usecols=["parent"],
            keep_default_na=False,
        ).parent
    )
    fps = []
    h = []
    checks = []
    for r in frame.itertuples():
        parent = parent_structure(r.smiles)
        if not parent:
            raise ValueError("No single organic parent " + r.key)
        fps.append(FINGERPRINT.GetFingerprintAsNumPy(Chem.MolFromSmiles(parent)))
        ids = tokenize(r.smiles, v)
        if not 2 < len(ids) <= 512:
            raise ValueError("Token length")
        observed = raw.encode(r.smiles)
        hidden = net(input_ids=torch.tensor([ids]), return_dict=True).last_hidden_state
        h.append(hidden[0, 1:-1].mean(0).numpy())
        checks.append(
            {
                "key": r.key,
                "tau_parent": parent,
                "tau_train": parent in train,
                "atom_tokens": len(ids) - 2,
                "unknown": ids.count(v["[UNK]"]),
                "released_same": ids == observed.ids,
                "released_roundtrip": "".join(observed.tokens[1:-1]) == r.smiles,
            }
        )
    f = np.stack(fps)
    z, heads = trained(f)
    return {
        "fingerprint": f,
        "chemberta": np.stack(h),
        "assay": z,
        "readout": heads,
    }, pd.DataFrame(checks)

"""Keep the four tissue prompts identical to the matched context study."""

import argparse
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

import context_forward as cf
from context_data import (
    CONTEXTS as STATES,
)
from context_data import (
    HERE,
    publish,
    read,
    stamp,
)
from context_data import (
    OUT as CTX,
)
from context_data import (
    REVISION as SNAPSHOT,
)

OUT = HERE / "multi"
FAST = ["+", "-", " +", " -"]


def verify():
    cf.cd.frozen()
    for name, h in json.loads((OUT / "inputs.json").read_text()).items():
        if stamp(HERE / name) != h:
            raise ValueError("Changed " + name)


def tokens(tok, model):
    table = read(OUT / "vocabulary.csv.gz")
    ref = json.loads((model / "decoders/tahoe/mean_delta_global.json").read_text())
    table = table[table.gene.isin(ref)].copy()
    ids = tok.convert_tokens_to_ids(list(table.gene))
    decoded = tok.convert_ids_to_tokens(ids)
    table["token"] = ids
    table = table[table.gene.eq(decoded)]
    if len(table) < 4000 or not table.token.is_unique or not table.gene.is_unique:
        raise ValueError("Missing gene tokens")
    return table.reset_index(drop=True)


def prompts(model):
    drugs = pd.DataFrame(json.loads((OUT / "panel.json").read_text()))
    drugs.um = drugs.um.astype(float)
    if len(drugs) < 2 or not drugs.um.eq(1).all() or not drugs.inchikey.is_unique:
        raise ValueError("Molecule inputs")
    ref = read(CTX / "prompts.csv.gz")
    text = []
    records = []
    for state, key, h, p in cf.prompts(drugs, CTX, model):
        if (
            key == "blank"
            and h != ref[ref.state.eq(state) & ref.key.eq("blank")].prompt_hash.item()
        ):
            raise ValueError("Tissue changed")
        records.append({"state": state, "key": key, "prompt_hash": h})
        text.append(p)
    index = pd.DataFrame(records)
    if (
        index.duplicated(["key", "state"]).any()
        or list(index.state.unique()) != list(STATES)
        or len(index) != 4 * (1 + len(drugs))
    ):
        raise ValueError("Prompt mismatch")
    return index, text


def lock(model):
    return {
        **{
            str(p.relative_to(HERE.parent)): stamp(p)
            for p in [
                OUT / "inputs.json",
                OUT / "tokens.csv.gz",
                OUT / "prompts.csv",
                HERE / "context_forward.py",
                HERE / "multi_inputs.py",
                HERE.parent / "generate.py",
            ]
        },
        **{
            k: stamp(model / k)
            for k in [
                "tokenizer.json",
                "config.json",
                "decoders/tahoe/mean_delta_global.json",
            ]
        },
        "revision": SNAPSHOT,
    }


def load(model):
    verify()
    if model.name != SNAPSHOT or json.loads((OUT / "prompts.json").read_text()) != lock(
        model
    ):
        raise ValueError("Prompt archive")
    df = read(OUT / "tokens.csv.gz")
    index, txt = prompts(model)
    if not index.equals(read(OUT / "prompts.csv")):
        raise ValueError("Prompts")
    return df, index, txt


def run(model, check):
    verify()
    index, _ = prompts(model)
    df = tokens(AutoTokenizer.from_pretrained(model, local_files_only=True), model)
    publish(OUT / "tokens.csv.gz", df, check)
    publish(OUT / "prompts.csv", index, check)
    publish(OUT / "prompts.json", lock(model), check)
    load(model)
    print(
        len(df),
        "genes",
        len(index),
        "inputs",
        index.prompt_hash.nunique(),
        "unique prompts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.model, a.check)

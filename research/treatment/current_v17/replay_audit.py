"""Check provenance of earlier experiments after updating script version checks."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SHA = re.compile(rb"[a-f0-9]{64}")


def verify(old, new, records):
    """Check source substitutions, including the pre-existing repeat report link."""
    updated = {}
    for path in new.rglob("*.py"):
        rel = path.relative_to(new)
        prior = old / rel
        if prior.exists():
            before, after = (
                sha256(prior.read_bytes()).hexdigest(),
                sha256(path.read_bytes()).hexdigest(),
            )
            if before != after:
                updated[before] = after
    # The 0.18.1 snapshot already had a link to the stricter repeat study.
    # Its manifest still hashed the README from before that link was added.
    note = Path("repeat_value/README.md")
    if "repeat_value/SHA256SUMS" in records:
        old_text = (old / note).read_bytes()
        if old_text != (new / note).read_bytes():
            raise ValueError("Report content changed")
        entries = (old / note.parent / "SHA256SUMS").read_text().splitlines()
        (stale,) = [row.split()[0] for row in entries if row.split()[-1] == "README.md"]
        updated[stale] = sha256(old_text).hexdigest()
    pending = {}
    for name, item in records.items():
        rel = Path(name)
        if (
            rel.is_absolute()
            or ".." in rel.parts
            or not (rel.name == "SHA256SUMS" or rel.suffix in (".sha256", ".json"))
        ):
            raise ValueError("Invalid manifest path")
        a, b = (old / rel).read_bytes(), (new / rel).read_bytes()
        if a == b or item != {
            "original": sha256(a).hexdigest(),
            "replay": sha256(b).hexdigest(),
        }:
            raise ValueError("Unexpected manifest hash " + name)
        pending[name] = (a, b)
    while pending:
        before = len(pending)
        for name, (old_bytes, new_bytes) in list(pending.items()):
            rewritten = SHA.sub(
                lambda m: updated.get(m[0].decode(), m[0].decode()).encode(), old_bytes
            )
            if rewritten == new_bytes:
                item = records[name]
                updated[item["original"]] = item["replay"]
                del pending[name]
        if len(pending) == before:
            raise ValueError("Changes beyond script hashes in " + str(sorted(pending)))
    if not records:
        raise ValueError("Empty audit")
    return len(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    n = verify(
        p.parse_args().original,
        ROOT,
        json.loads((HERE / "replay_changes.json").read_text()),
    )
    print(n, "manifests checked against the original snapshot")

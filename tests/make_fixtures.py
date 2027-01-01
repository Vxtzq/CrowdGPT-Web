"""Writes tests/fixtures/desktop.json with the desktop client's own code.

    python tests/make_fixtures.py /path/to/CrowdGPT

Needs numpy. Only run it again when the desktop client changes one of these formats.
"""
import hashlib
import importlib.util
import json
import pathlib
import sys
import types

import numpy as np

client = pathlib.Path(sys.argv[1])
sys.modules.setdefault("torch", types.ModuleType("torch"))  # spk2.py imports it, the codec below doesn't use it
spec = importlib.util.spec_from_file_location("spk2", client / "crowdgpt/client/transfer/spk2.py")
spk2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spk2)

permutations = []
for n, slot, epoch in [(1, 0, 0), (2, 1, 0), (1279, 0, 0), (1279, 0, 1), (4096, 7, 3), (5000, 2**32 - 1, 2)]:
    p = np.random.RandomState([slot, epoch]).permutation(n).astype("<u4")
    permutations.append({"n": n, "slot": slot, "epoch": epoch, "first": p[:4].tolist(),
                         "sha256": hashlib.sha256(p.tobytes()).hexdigest()})

chunks = []
rng = np.random.RandomState(1234)
for name, sign in [("both signs", None), ("positive", 1), ("negative", -1)]:
    mags = rng.permutation(4096) + 1  # all different, so the top 256 is the same whatever the sort
    signs = rng.choice([-1, 1], 4096) if sign is None else np.full(4096, sign)
    v = (mags * signs / 65536).astype(np.float32)
    idx = np.sort(np.argsort(-np.abs(v), kind="stable")[:256])
    codes, cents = spk2.quantise_2bit(v[idx])
    block = idx.astype("<u2").tobytes() + spk2.pack_2bit(codes) + np.asarray(cents).astype("<f2").tobytes()
    chunks.append({"name": name, "scaled": (mags * signs).tolist(), "block": block.hex()})

out = pathlib.Path(__file__).parent / "fixtures" / "desktop.json"
out.write_text(json.dumps({"permutations": permutations, "chunks": chunks}, separators=(",", ":")) + "\n")

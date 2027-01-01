"""Puts the saved codes into codes.npz for check2.py: arrays only, no IDs.   python load2.py ADNI FILES.json CODES.npz"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

adni, files, ids = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), None
RUNS, SPLITS, TRAIN, PEOPLE = (42, 1, 2), ("train", "val", "test"), 1121, 1552


def one(name):
    global ids
    path, sha = files[name]
    assert hashlib.sha256((adni / path).read_bytes()).hexdigest().startswith(sha), f"{name} is not the checked file"
    with np.load(adni / path) as d:
        here = [d[f"ids_{s}"].astype(str) for s in SPLITS]
        code = np.concatenate([d[f"code_{s}"] for s in SPLITS], 1).astype(np.float64)
    ids = ids or here
    assert all(np.array_equal(a, b) for a, b in zip(ids, here)), f"{name}: other people or another order"
    assert code.shape == (2, PEOPLE, 512) and np.isfinite(code).all() and (code.std(1) > 0).all(), f"{name}: shape or values"
    return code


out = {to: np.stack([one(f"{kind}_{s}") for s in RUNS]) for to, kind in (("reg", "regions"), ("whole", "whole"), ("extra_tuned_autoencoder", "ae_whole"))}
assert len(ids[0]) == TRAIN and len(set(np.concatenate(ids))) == PEOPLE, "one scan pair a person"
assert not any(np.array_equal(v[i], v[j]) for v in out.values() for i in range(3) for j in range(i)), "two runs are the same"
np.savez(sys.argv[3], is_new=np.arange(PEOPLE) >= TRAIN, **out)
print("LOADED", {k: v.shape for k, v in out.items()}, "new people", PEOPLE - TRAIN, flush=True)

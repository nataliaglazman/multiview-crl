"""Stage 480 (RULES.md, check 3): the saved codes. Every file must have its checksum and the same people in the same order; no ID is printed or saved."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE, SPLITS = Path(__file__).resolve().parent, ("train", "val", "test")
TRAIN, PEOPLE = int(os.environ.get("S480_TRAIN", 1121)), int(os.environ.get("S480_PEOPLE", 1552))   # S480_*: only the trial on made-up people sets them
FILES = json.loads((HERE / "files480.json").read_text())
KINDS = [k for k in FILES if k not in ("regions", "ids")]


def checked(adni, name, i):
    path, sha = FILES[name][i]
    if not hashlib.sha256((adni / path).read_bytes()).hexdigest().startswith(sha):
        raise SystemExit(f"CHECK 3 FAILS: {name}, copy {i}, is not the file it should be")
    return adni / path


def code(adni, name, i):
    """(2 scans, everybody, numbers) of copy i; training people first."""
    who = np.load(checked(adni, "ids", 0)).astype(str)
    i = min(i, len(FILES[name]) - 1)
    with np.load(checked(adni, name, i)) as d:
        if name == "LD after NP":       # stage 418's cleaned codes, whose rows are stage 384's people
            x = d["clean"]
        elif name == "LD's own numbers":   # T1's 256, then FLAIR's
            if str(d["ids"]) != hashlib.sha256("\n".join(who[:TRAIN]).encode()).hexdigest():
                raise SystemExit("CHECK 3 FAILS: the task's numbers are of other people")
            x = np.stack(np.split(np.concatenate([d["train"], d["rest"]]), 2, axis=1))
        else:
            if not np.array_equal(np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS]), who):
                raise SystemExit(f"CHECK 3 FAILS: {name}, copy {i}: other people or another order")
            x = np.concatenate([d[f"code_{s}"] for s in SPLITS], 1)
    x = np.asarray(x, np.float64)
    if x.shape[:2] != (2, PEOPLE) or x.shape[2] != (256 if name == "LD's own numbers" else 512) or not np.isfinite(x).all() or not (x.std(1) > 0).all() or len(set(who)) != PEOPLE:
        raise SystemExit(f"CHECK 3 FAILS: {name}, copy {i}: shape or values")
    return x

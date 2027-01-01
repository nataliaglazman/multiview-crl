"""Stage 476 (RULES.md): attempt 25's network (stage 418), whose code must say other numbers: those that the T1-FLAIR pairs chose (asked_F.npz or asked_I.npz, made by check476.py).
  python run476.py train ASKED BANK RUN cold STEPS EVERY ...     warm.py, local415.py and aim418.py are stage 418 l9's, byte for byte; S415_BOXES names the boxes
  python run476.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json     the run is stage 333's but for its task; writes its curves (runl418.check)"""
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np

import runl418 as R

SHAS = {"warm": "f08825ef319e", "local415": "97ef4359c192", "aim418": "a5887a0f0fba", "fly418": "299c41162b95"}
KIND = {"F": "random", "I": "inner"}


def named(run):
    found = re.search(r"_aimpairs476([FI])_c512_20k_j1p5_", Path(run).name)
    if not found:
        raise SystemExit(f"REFUSED: {run} is not a run of stage 476")
    return KIND[found[1]], 0.0


R.named = named


def train(asked, *arguments):
    import aim418
    import fly418
    import local415
    import pairs476
    import region305
    import torch
    import warm

    sha = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:12] for m in (warm, local415, aim418, fly418)}
    bank, run = arguments[0], Path(arguments[1])
    after = lambda flag: arguments[arguments.index(flag) + 1]
    kind, small = named(run)
    if sha != SHAS or "--cut-residual" not in arguments or (after("--jitter"), after("--rotate")) != ("1.5", "3") or {"--shared-jitter", "--imix"} & set(arguments):
        raise SystemExit(f"REFUSED: {sha}, run {run.name}, or moves that are not attempt 25's")
    flies, who = pairs476.load(asked)
    ids = np.load(f"{bank}/train_ids.npy", allow_pickle=True).astype(str)
    edge = np.load(f"{bank}/train_t1.npy", mmap_mode="r").shape[1]
    if {f.kind for f in flies} != {kind} or who != hashlib.sha256("\n".join(ids).encode()).hexdigest() or any(f.shape != (edge,) * 3 for f in flies) or flies[0].matrix.shape[1] != flies[1].matrix.shape[1]:
        raise SystemExit(f"REFUSED: numbers of kind {[f.kind for f in flies]}, of other people, or of other scans")
    warm.Bank = region305.region_bank(warm.Bank, np.ones((edge,) * 3, bool))
    warm.print = R.watched(print, run, int(os.environ.get("S418_LOOK", R.LOOK_AT)))
    people = {}
    for name, split in (("training people", "train"), ("other people", "val")):
        scans = [np.load(f"{bank}/{split}_{v}.npy", mmap_mode="r") for v in ("t1", "flair")]
        few = np.linspace(0, len(scans[0]) - 1, min(128, len(scans[0]))).astype(int)
        people[name] = [np.asarray(x[few], np.float32) for x in scans]
    k = flies[0].matrix.shape[1]   # aim418's fixed line (attempt 25's place for it) stays, and passes the numbers on as they are
    aim418.switch_on(small, flies, None, [(np.eye(k, dtype=np.float32), np.zeros(k, np.float32))] * 2, people)
    print(f"stage 476: the numbers are the {kind} ones that the pairs chose, {k} a scan type, each code its own scan's", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": R.check}[what](*rest))

"""Stage 438's rehearsal of the training jobs on made-up scans.
   python world438.py splits BANK ADNI            stage 424's made-up scans (340 + 34 + 34 people) as two splits laid out like stage 418's; b's test people are among a's training people and the other way round
   python world438.py driver CHECK438.py ARGS...  check438.py as the job runs it, for this many people and for runs too short for the loss to halve (check_mock438.py tries that gate as written)"""
import importlib.util
import sys
from pathlib import Path

import numpy as np


def splits(bank, adni):
    bank, adni = Path(bank), Path(adni)
    d = {(s, v): np.load(bank / f"{s}_{v}.npy") for s in ("train", "val", "test") for v in ("ids", "t1", "flair")}
    for name in "ab":
        out = adni / "stage418n2" / name
        (out / "bank_n4_96").mkdir(parents=True)
        (out / "local").mkdir()
        e = dict(d)
        if name == "b":
            for v in ("ids", "t1", "flair"):
                n = len(d["test", v])
                e["train", v], e["test", v] = np.concatenate([d["train", v][n:], d["test", v]]), d["train", v][:n]
        for (s, v), x in e.items():
            np.save(out / "bank_n4_96" / f"{s}_{v}.npy", x)
        (out / "bank_n4_96/bank_meta.json").write_text((bank / "bank_meta.json").read_text())
        ids = np.concatenate([e[s, "ids"] for s in ("train", "val", "test")])
        np.save(out / "ids.npy", ids)
        rows = np.flatnonzero(~np.isin(ids, e["val", "ids"]))
        np.savez(out / "local/people.npz", rows=rows, held=np.isin(ids[rows], e["test", "ids"]))


def driver(script, what, *arguments):
    spec = importlib.util.spec_from_file_location("check438", script)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.TRAIN, m.NEW, m.HALF = 340, 34, 0.95
    {"run": m.run, "people": m.people}[what](*arguments)


if __name__ == "__main__":
    {"splits": splits, "driver": driver}[sys.argv[1]](*sys.argv[2:])

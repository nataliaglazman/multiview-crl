"""Made-up ADNI for stage 331's tests and rehearsal: stage 318's 430 made-up people and code files (world318.py, world323b.py), a table with FreeSurfer's names,
and the saved reads that gate 2 compares with, made by the original scripts. No real data.

    python world331.py make ROOT                   writes ROOT/adni as the job finds it on the cluster
    python world331.py driver SCRIPT ARGS...       SCRIPT run as the job runs it, with the made-up table in place of ADNI's"""
import contextlib
import functools
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import both304 as B
import code_to_code as CC
import core281 as C
import score281 as S
import score305 as SC
import world318 as X
import world323b as Y

NAMES = sorted(x for x in json.loads((Path(CC.__file__).parent / "measure_names.json").read_text()) if x[-2:] in ("SV", "SA", "TA", "CV"))
R0 = np.random.default_rng(331)
VALUES = (X.Z @ (R0.standard_normal((6, len(NAMES))) * R0.uniform(0.2, 1, (6, len(NAMES)))) + 0.4 * R0.standard_normal((430, len(NAMES))))[X.ROWS] * 3 + 7
FOLDS = CC.fold_list


def table(name, _ids, _a):
    assert name == "whole"
    return list(NAMES), X.ROWS, VALUES, None, C.BOOT_SEED_FS


@contextlib.contextmanager
def tables():
    with mock.patch.object(B, "table", table), mock.patch.object(CC, "fold_list", lambda n: FOLDS(n, 2)):
        yield


def make(root):
    adni = Path(root) / "adni"
    whole, regional, ae = X.codes("better")
    for s in S.SEEDS:
        for kind, x in (("Rstop", whole[s]), ("ae512", ae[s])):
            path = S.code_paths(adni)[0][f"{kind}_s{s}"]
            X.write(path.parent, path.stem, x)
        X.write(adni / "stage305" / "joined", f"{SC.ER}_s{s}", regional[s])
    rep = X.reps_of("better")[S.IMAGE]
    for name, x in (("image_s0", np.concatenate([rep[3], rep[4]], axis=1)), ("W512_s0", Y.plain(1, 1, 512, 24)), ("P32_s0", Y.plain(2, 16, 32, 32))):
        X.write(adni / "stage317" / "codes", name, x)
    reps = X.reps_of("better")
    regions = {f"{SC.ER}_s{s}": ("code", regional[s].shape[2], None, regional[s][:, :250], regional[s][:, 250:]) for s in S.SEEDS}
    with tables():
        saved = {"names": NAMES}
        for h in B.HOW:
            r2 = B.read(reps, X.ROWS, 250, VALUES, None, C.BOOT_SEED_FS, h, B.CODES["R"] + B.CODES["A"])[0]
            saved[h] = {"R_seeds": r2[:3].tolist(), "A_seeds": r2[3:].tolist()}
        (adni / "stage304" / "quick").mkdir(parents=True)
        (adni / "stage304" / "quick" / "result.json").write_text(json.dumps({"whole": saved}))
        some = [i for i, x in enumerate(NAMES) if x in ("ST154SV", "ST37SV", "ST128SV", "ST29SV", "ST96SV", "ST61SV")]
        (adni / "stage323" / "parts").mkdir(parents=True)
        for c, q in (("R", {x: reps[x] for x in B.CODES["R"]}), ("E", regions)):
            r2 = B.read(q, X.ROWS, 250, VALUES[:, some], None, C.BOOT_SEED_FS, "both", list(q))[0]
            for i in range(6):
                np.savez(adni / "stage323" / "parts" / f"best_both_{c}_0_{i}of6.npz", names=[NAMES[some[i]]], unread=np.repeat(1 - r2[:, None, [i]], 3, axis=1))
    return adni


if __name__ == "__main__":
    if sys.argv[1] == "make":
        print("MADE", make(sys.argv[2]))
    else:
        sys.argv = sys.argv[2:]
        with tables():
            runpy.run_path(sys.argv[0], run_name="__main__")

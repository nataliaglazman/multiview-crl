"""Stage 384's rehearsal of the CPU jobs, on made-up people. No real data. After stage 376's world376.py.
   python world384r.py make CHECKOUT       the ADNI folder as the jobs find it: 430 people, 300 with 253 measures. The public contrastive features hold signals our codes lack; the layer holds what the code holds
   python world384r.py driver SCRIPT ARGS  SCRIPT run as the job runs it, with the made-up table and covariates, and 20 studies a measure"""
import json
import runpy
import sys
from argparse import Namespace
from pathlib import Path

import bias304 as F
import both304 as B
import core281 as C
import numpy as np

F.K = 20
N_TRAIN, N, D = 250, 430, 24
R = np.random.default_rng(384)
Z, E = R.standard_normal((N, D)), R.standard_normal((N, 6))
ROWS = np.sort(np.r_[R.choice(N_TRAIN, 220, replace=False), N_TRAIN + R.choice(N - N_TRAIN, 80, replace=False)])
IDS = np.array([f"made{i:05d}" for i in range(N)])
SPLIT = {"train": slice(0, 250), "val": slice(250, 350), "test": slice(350, N)}
H = Path(__file__).resolve().parent
NAMES = [x["name"] for x in json.loads((H.parent / "stage371/measures371.json").read_text())["measures"]]
ORDER = np.random.default_rng(5).permutation(253)
Y = (Z @ R.standard_normal((D, 253)) / D**0.5 + E @ R.standard_normal((6, 253)) / 6**0.5 + 0.3 * R.standard_normal((N, 253)))[:, ORDER]
TABLE = [NAMES[i] for i in ORDER]
COV, AT = np.column_stack([Z[ROWS, 0] > 0, R.standard_normal((300, 4))]).astype(float), np.sort(R.choice(300, 290, replace=False))


def table(name, ids, _a):
    assert name == "whole" and np.array_equal(np.concatenate(ids), IDS)
    return TABLE, ROWS, Y[ROWS], None, C.BOOT_SEED_FS


def make(root):
    import all371 as X
    import read384 as Q
    import score305 as S
    import score375 as V
    import score376 as T

    adni = Path(root) / "out/burden_feasibility_20261102/adni"
    r = np.random.default_rng(1)
    code = lambda s, w, noise: np.stack([s @ r.standard_normal((s.shape[1], w)) / s.shape[1] ** 0.5 + noise * r.standard_normal((N, w)) for _ in range(2)])

    def save(path, x):
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in SPLIT.items()}, {a: IDS[b] for a, b in SPLIT.items()}, {"made": "up"})

    f = {k: code(Z, 512, 1.5) for k in ("Rc0", "Rc1", "Rc2")} | {"Ra": code(Z[:, :20], 512, 1.5), "O": code(E, 512, 2.0), "Ks": code(E, 512, 3.0), "Kl": code(E, 2048, 3.0)}
    for k, x in f.items():
        save(adni / Q.CODES[k], x)
    for i in range(3):
        save(adni / T.FILES["FV"][i][0], np.concatenate([f[f"Rc{i}"], f["O"]], axis=2))
    B.table = table
    (adni / "stage371/parts").mkdir(parents=True, exist_ok=True)
    (adni / "stage376/parts").mkdir(parents=True, exist_ok=True)
    import multiprocessing

    global one

    def one(t):
        k, h, i = t
        if k == "FV":
            T.score_cmd(Namespace(out=str(adni / f"stage376/parts/bias_FV_{h}_{i}.npz"), kind="FV", how=h, chunk=str(i), adni=str(adni)))
        else:
            X.score_cmd(Namespace(out=str(adni / f"stage371/parts/bias_{k}_{h}_{i}.npz"), test="bias", kind=k, how=h, chunk=str(i), adni=str(adni), folds=None))

    with multiprocessing.get_context("fork").Pool(7) as pool:
        pool.map(one, [(k, h, i) for k in ("F16", "Ap", "FV") for h in Q.HOWS for i in range(18)], chunksize=1)
    out = adni / "stage384"
    (out / "layers").mkdir(parents=True, exist_ok=True)
    np.save(out / "ids.npy", IDS)
    for k, s in (("S", np.hstack([Z, E])), ("V", np.hstack([Z, E])), ("M", Z), ("D", Z), ("U", Z[:, :2])):
        x = np.stack([s @ r.standard_normal((s.shape[1], 256 * 128)) / s.shape[1] ** 0.5 + 3 * r.standard_normal((N, 256 * 128)) for _ in range(2)])
        np.savez(out / f"features_{k}.npz", features=x.reshape(2, N, 256, 128).transpose(0, 2, 1, 3).astype(np.float32), ids=IDS)
    for k in ("Wc_s42", "Wc_s1", "Wc_s2", "Wa_s42", "Wu_s42"):
        for g in range(16):
            x = code(Z[:, :3] if k[1] == "u" else Z, 300, 2.0).astype(np.float32)
            x[:, :, :20] = 0.25  # cells where nobody has brain
            x[:, :, 20:24] = 0
            x[0, 7 + g, 20] = 5.0  # and where one person has a little
            np.savez(out / f"layers/{k}_g{g:02d}.npz", x=x, gap=0.0, step=2000)


    extra(root)


def extra(root):
    """The described additions: the finer and the old whole-brain network's codes, and the averaged looks."""
    import read384 as Q
    import score305 as S

    adni, r = Path(root) / "out/burden_feasibility_20261102/adni", np.random.default_rng(2)
    code = lambda s, w, noise: np.stack([s @ r.standard_normal((s.shape[1], w)) / s.shape[1] ** 0.5 + noise * r.standard_normal((N, w)) for _ in range(2)])
    for k, f in Q.MORE.items():
        path, x = adni / f, code(Z[:, : 20 if k[0] == "F" else 16], 512, 1.5)
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in SPLIT.items()}, {a: IDS[b] for a, b in SPLIT.items()}, {"made": "up"})
    for d in ("looks", "averaged"):
        (adni / "stage384" / d).mkdir(parents=True, exist_ok=True)
    for run in Q.LOOKED.values():
        for g in Q.REGIONS:
            np.savez(adni / f"stage384/{run}_{g}.npz", x=code(Z, 32, 1.0).astype(np.float32))


def driver():
    B.table = table
    sys.argv = sys.argv[2:]
    if sys.argv[0].endswith("read384.py"):
        import read384

        read384.covariates = lambda _a, _ids, _rows: (COV[AT], AT)
        raise SystemExit(read384.main())
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    {"make": make, "extra": extra}.get(sys.argv[1], lambda _: driver())(sys.argv[2])

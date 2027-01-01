"""Makes a made-up adni/ folder, so that job_score.sh runs whole on the PC: real code widths, and either the real number of
people (full: 1,121 + 275 + 156) or fewer (small: 300 + 90 + 50; the split's cost grows with the cube of the training people).
  python trial_make.py ADNI_DIR STAGE290_SCORE.json small|full
R1 holds .05 of planted detail in both scan types that P1 lacks; the narrower codes are R1's codes squeezed to 256, 128 and
64 units, 128 and 64 with noise. Scans are 32^3. IDs have ADNI's form, so that a leak into a result would be caught."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

import score311 as S
import score313 as Z
import sim313 as M
import split311 as X

root, ref290 = Path(sys.argv[1]), sys.argv[2]
n_tr, n_val, n_test = {"small": (300, 90, 50), "full": (1121, 275, 156)}[sys.argv[3]]
n_new, n_all = n_val + n_test, n_tr + n_val + n_test
rng = np.random.default_rng(313)
codes = {k: {s: (tr[:, :n_tr], new[:, :n_new]) for s, (tr, new) in v.items()} for k, v in M.make(rng, "both scans .05", 1.0).items()}
squeeze = lambda kind, u, noise=0.0: {s: tuple((lambda y: y + noise * rng.standard_normal(y.shape))(x @ q) for x in codes[kind][s])
                                      for s in X.SEEDS for q in [np.linalg.qr(rng.standard_normal((512, u)))[0]]}
codes.update(P1t={s: tuple(x + .2 * rng.standard_normal(x.shape) for x in codes["P1"][s]) for s in X.SEEDS}, R256=squeeze("R1", 256), R128=squeeze("R1", 128, .3),
             R64=squeeze("R1", 64, .6), C1=squeeze("R1", 64), A1=squeeze("P1", 64), C2=squeeze("Rstop", 64), A2=squeeze("ae512", 64))
own = rng.standard_normal((n_all, 2))
for s in X.SEEDS:
    turn = np.linalg.qr(rng.standard_normal((64, 2)))[0].T
    codes["C1"][s] = tuple(x + 2.5 * x.std() * (own[a:b] @ turn)[None] for x, a, b in zip(codes["C1"][s], (0, n_tr), (n_tr, n_all)))
ids = np.array([f"{i % 900:03d}_S_{1000 + i}" for i in range(n_all)])
parts = {"train": slice(0, n_tr), "val": slice(n_tr, n_tr + n_val), "test": slice(n_tr + n_val, n_all)}
stop = {"P1": 8000, "R256": 10000, "R128": 12000, "R64": 8000}
for tag, step in stop.items():
    for s in X.SEEDS:
        f = root / f"stage313/stops/{tag}_s{s}.txt"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"{step} {Z.TWIN[s]}\n" if tag == "P1" else f"{step}\n")
        (root / f"stage313/DONE_{tag}_s{s}").write_text("DONE\n")
files = Z.paths(root)
for kind, seeds in codes.items():
    for s, (tr, new) in seeds.items():
        f, step = files[kind][s]
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, code_train=tr.astype(np.float32), code_val=new[:, :n_val].astype(np.float32), code_test=new[:, n_val:].astype(np.float32),
                 **{f"ids_{k}": ids[v] for k, v in parts.items()}, meta=np.array(json.dumps({"step": step or 0})))
bank = root / "bank_n4_192"
bank.mkdir(parents=True, exist_ok=True)
for v, view in enumerate(("t1", "flair")):
    vols = rng.uniform(.5, 1.5, (n_all, 32, 32, 32)).astype(np.float16)
    vols[:, 8:16, 8:16, 8:16] += (.2 * np.concatenate([codes["R1"][42][0][v], codes["R1"][42][1][v]])[:, 0])[:, None, None, None].astype(np.float16)
    vols[:, :4] = 0
    for k, part in parts.items():
        np.save(bank / f"{k}_{view}.npy", vols[part])
for k, part in parts.items():
    np.save(bank / f"{k}_ids.npy", ids[part])
for tag, (name, kind) in {"P1": ("c512_20k_j3_aerecon5", "rebuild"), "R1": ("c512_20k_j3_aeenc5", "c"), **{w: (f"c{u}_20k_j3_aeenc5", "c") for w, u in Z.WIDTHS.items()}}.items():
    for s in X.SEEDS:
        run, best = Z.RUN.format(name, s), Z.TWIN[s] if tag == "R1" else stop[tag]
        rows = [{"step": k, "heldout": {"heldout_loss": .05 + abs(k - best) / 1e6}, "heldout_recon": .30 + abs(k - best) / 1e6} for k in range(0, 20001, 2000)]
        (root / "runs" / run).mkdir(parents=True, exist_ok=True)
        (root / "runs" / run / "report.json").write_text(json.dumps({"history": rows}))
        (root / "logs").mkdir(exist_ok=True)
        (root / "logs" / f"{run}.log").write_text("step    50 global 2.100 recon 0.740 1.10s/step\nstep 20000 global 0.006 recon 0.170 1.12s/step\nDONE\n")
names = [f"M{i}" for i in range(11)] + [Z.LESION]
(root / "stage281").mkdir(exist_ok=True)
(root / "stage281/score.json").write_text(json.dumps({"freesurfer": {"whole": {"features": [{"name": n, "image_readable_old": i > 2} for i, n in enumerate(names)]}}}))
(root / "stage290").mkdir(exist_ok=True)
shutil.copy(ref290, root / "stage290/score.json")
print("made", len(codes), "kinds of code,", sum(1 for _ in root.rglob("*")), "files")

"""Stage 300: why are E's blocks less alike between seeds than C's? Post hoc, described, no training (plan: NOTES.md, 22 Dec).
Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python seeds300_steps.py export     # C's blocks from the saved step-20,000 models, 1,000 test subjects (GPU, inference)
    python seeds300_steps.py split OUT.json ARM     # a_new-style split of one arm (ER, R or R20k): same scan, other scan
    python seeds300_steps.py style OUT.json         # stage 184's truth_shares for R20k, R and E10
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if sys.argv[1] == "split":
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import seeds300 as S  # noqa: E402

A = S.S184
SOURCES = S.SEEDS[: int(os.environ.get("NSRC", "2"))]  # source seeds; every other seed is a target
CODE20 = HERE / "codes" / "r275_step20k_s{}.npz"


def export():
    import argparse

    import torch

    sys.path.insert(0, str(HERE.parent / "stage275"))
    import export275 as X
    import parcel_warm as PW

    warm = PW.C.load_warm()
    device = warm.pick_device()
    bank = None
    for seed in S.SEEDS:
        run = S.D / "runs" / f"{X.PREFIX}_s{seed}"
        report = json.loads((run / "report.json").read_text())
        r = report["args"]
        a = argparse.Namespace(bank=r["bank"], parcels=str(X.PARCELS), key=r["key"], jitter=float(r["jitter"]), rotate=float(r["rotate"]))
        names, masks, margin = PW.setup(a)
        if names != report["parcels"] or PW.masks_sha256(a.parcels) != report["masks_sha256"]:
            raise SystemExit("the parcels differ from the run's")
        units = int(report["units"])
        _, model, pools, box = PW.build(warm, int(r["seed"]), units, r["t1key"], a.bank, device, names, masks, margin, bool(report.get("untied")))
        masks_t = PW.mask_tensors(names, masks, device)
        if bank is None:
            bank = PW.open_bank(warm, a.bank, "test", r["t1key"], 1000, no_residual=True)
        for name in (("model.pt", "model_20000.pt") if seed == S.SEEDS[0] else ("model_20000.pt",)):
            state = torch.load(run / name, map_location=device)
            model.load_state_dict(state["model"])
            pools.load_state_dict(state["pools"])
            code = np.stack([np.asarray(c, np.float32) for c in PW.codes(model, pools, bank, device, names, masks_t, box, units)])
            if name == "model.pt":
                want = np.load(HERE.parent / "stage286" / "codes" / f"r275_s{seed}.npz")["code_test"]
                gap = np.abs(code - want).max() / want.std()
                print(f"gate: seed {seed} step {int(state['step'])} against stage 286's stored code, largest gap {gap:.1e} SD", flush=True)
                if gap > 1e-3:
                    raise SystemExit("the export differs from the stored code")
                continue
            if int(state["step"]) != 20000:
                raise SystemExit(f"{run}/{name} is step {state['step']}")
            np.savez_compressed(str(CODE20).format(seed), code_test=code, zc_test=np.asarray(bank.zc, np.float32))
            print(f"seed {seed}: step {int(state['step'])}, {code.shape}", flush=True)


def load():
    paths = S.load()
    if Path(str(CODE20).format(166)).exists():
        for s in S.SEEDS:
            z = np.load(str(CODE20).format(s))
            if not np.array_equal(z["zc_test"], np.load(paths[("ER", 166)])["zc_test"]):
                raise SystemExit("other test subjects")
            S.CODES[("R20k", s)] = z["code_test"].astype(np.float64)


def job(a):
    arm, p, s, v = a
    cut = slice(8 * p, 8 * p + 8)
    others = [t for t in S.SEEDS if t != s]
    keys = [("a", t, v) for t in others] + [("w", s, 1 - v)] + [("s", t, 1 - v) for t in others]
    targets = [S.turned(S.CODES[(arm, t)][u][:, cut]) for _, t, u in keys]
    fits = A.cross_fit(S.CODES[(arm, s)][v][:, cut], targets, A.fold_list(len(targets[0])))
    return [(p, s, t, what, A.scores(y, q["kernel"])["a"]) for (what, t, _), (y, q) in zip(keys, fits)]


def split(out, arm):
    load()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "3"))) as ex:
        rows = [r for part in ex.map(job, [(arm, p, s, v) for p in range(16) for s in SOURCES for v in range(2)]) for r in part]
    per = {w: [float(np.median([np.mean([x[4] for x in rows if x[:4] == (p, i, j, w)]) for i, j in sorted({(x[1], x[2]) for x in rows if x[0] == p and x[3] == w})]))
               for p in range(16)] for w in ("a", "w", "s")}
    rest = [p for p in range(16) if p != 9]
    print(f"{arm:5s} median of the 15 parcels without g09: same scan a {np.median([per['a'][p] for p in rest]):.3f} | own other scan w "
          f"{np.median([per['w'][p] for p in rest]):.3f} | other seed's other scan s {np.median([per['s'][p] for p in rest]):.3f} | w - s, median "
          f"{np.median([per['w'][p] - per['s'][p] for p in rest]):.3f}, largest {max(per['w'][p] - per['s'][p] for p in rest):.3f} || g09: "
          f"{per['a'][9]:.3f} {per['w'][9]:.3f} {per['s'][9]:.3f}")
    Path(out).write_text(json.dumps(per, indent=1))


def style(out):
    load()
    zc = np.load(HERE / "codes" / "er_s166.npz")["zc_test"].astype(np.float64)
    with np.load(A.SYN_STYLE) as d:
        st = np.hstack([d["t1"], d["flair"]]).astype(np.float64)[: len(zc)]
    codes = {f"{arm}/{p}/{s}": np.stack([S.turned(S.CODES[(arm, s)][v][:, 8 * p:8 * p + 8]) for v in range(2)])
             for arm in ("R", "R20k") for p in range(16) for s in S.SEEDS}
    codes.update({f"E10/0/{s}": np.stack([S.turned(c) for c in S.CODES[(arm, s)]]) for arm, s in S.CODES if arm == "E10"})
    got = A.truth_shares(codes, zc[:, [0, 1, 2, 5, 6, 7, 8]], st, A.fold_list(len(zc)))
    res = {}
    for arm in ("R", "R20k", "E10"):
        for src in ("content", "style"):
            per = {}
            for k in got:
                if k.startswith(arm + "/"):
                    per.setdefault(k.split("/")[1], []).append(np.mean([got[k][src][w]["kernel"] for w in A.VIEWS]))
            res[f"{arm}/{src}"] = {p: float(np.median(v)) for p, v in per.items()}
        print(f"{arm:5s} median over parcels: from the seven factors {np.median(list(res[f'{arm}/content'].values())):.3f}, from style {np.median(list(res[f'{arm}/style'].values())):.3f}")
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"export": export, "split": lambda: split(sys.argv[2], sys.argv[3]), "style": lambda: style(sys.argv[2])}[sys.argv[1]]()

"""Stage 398, ADDENDUM.md point 4 (described only): the loudest patterns of the unchanged scans, read like a code.   loud398.py numbers | read      -> loud.npz, loud.json"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S.parent / "stage302"), str(S.parent / "stage278"), str(S.parent / "stage326")]
KS, SEEDS, VIEWS = (11, 44, 64, 128, 256, 512), range(6, 11), {"T1": ("t1_04", 1), "FLAIR": ("flair", 2)}
OLD = str(S.parent / "stage302/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_nb1999_codebatch_predict0_c11_20k_s{}.npz")


def numbers():
    import quiet398 as Q
    out = {}
    for scan, (view, _) in VIEWS.items():
        with np.load(Q.STORE / f"fit_{view}.npz") as f:
            at, mean, patterns, var = f["at"], f["mean"], f["patterns"][:512], f["var"]
        y = Q.flat(Q.OLD, "test", view, at) - mean.astype(np.float32)
        out[scan] = y @ patterns.T
        out[f"{scan} share"] = np.cumsum(out[scan].astype(float).var(0))[[k - 1 for k in KS]] / y.var(0, dtype=np.float64).sum()
        gap = np.abs(patterns @ patterns.T - np.eye(512)).max()
        print(scan, "patterns at right angles within", gap, "; share of the new people's variance:", dict(zip(KS, out[f"{scan} share"].round(3).tolist())), "; training variance falls:", bool((np.diff(var) <= 0).all()))
    np.savez(S / "loud.npz", **out)


def one(job):
    import read326 as W
    import tally as T
    from threadpoolctl import threadpool_limits
    how, scan, k, seed = job
    with threadpool_limits(limits=1), np.load(S / "loud.npz") as z, np.load(OLD.format(seed or 6), allow_pickle=True) as b:
        own, code = b["z_own"].astype(float), b[f"emb_view{VIEWS[scan][1]}"].astype(float)
        x = z[scan][:, :k].astype(float)
        if "natural" in how:
            q, _ = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))
            x = x @ q
        if "shuffled" in how:
            x = x[np.random.default_rng(1).permutation(len(x))]
        widths = [k] * bool(k)
        if seed:
            x, widths = np.c_[x, code], widths + [11]
        r2 = T.read_view(x, own)["r2"] if how.startswith("A") else W.read(x, own, widths)
        return job, [float(v) for v in r2]


def read():
    import quiet398 as Q
    zc = np.load(Q.OLD / "test_zc.npy")
    for s in SEEDS:
        with np.load(OLD.format(s), allow_pickle=True) as b:
            names = json.loads(str(b["meta"]))["content_factor_names"]
            assert np.allclose(b["z_own"][:, names.index("spot")], zc[:, 3], atol=1e-5) or abs(np.corrcoef(b["z_own"][:, names.index("spot")], zc[:, 3])[0, 1]) > .999999, "not the same people"
    i, t0, got = names.index("spot"), time.time(), {}
    jobs = [("A", v, 0, s) for v in VIEWS for s in SEEDS] + [("A", v, k, 0) for v in VIEWS for k in KS] + [("A shuffled", v, 64, 0) for v in VIEWS]
    jobs += [("A", v, k, s) for k in KS for v in VIEWS for s in SEEDS]
    jobs += [("B", v, k, 0) for k in KS for v in VIEWS] + [("B natural", v, k, 0) for k in KS for v in VIEWS] + [("B natural shuffled", v, 512, 0) for v in VIEWS]
    jobs += [("B natural", v, k, s) for k in (64, 256, 512) for s in SEEDS for v in VIEWS]
    past = json.loads((S.parent / "stage302/run/scores_wr.json").read_text())["rows"]
    with ProcessPoolExecutor(4) as pool:
        for job, r in pool.map(one, jobs):
            got[job] = r
            how, scan, k, s = job
            note = f" gap to stage 302 {max(abs(a - b) for a, b in zip(r, past[f'wr_s{s}'][scan]['r2'])):.1e}" if s and not k else ""
            print(f"{time.time() - t0:5.0f} s {how:18s} {scan:5s} K {k:3d} seed {s}: spot {r[i]:.3f}" + ("" if s else "  " + " ".join(f"{n} {v:.2f}" for n, v in zip(names, r))) + note, flush=True)
            (S / "loud.json").write_text(json.dumps({"names": names, "rows": [[*j, v] for j, v in got.items()]}) + "\n")
    print("LOUD DONE")


if __name__ == "__main__":
    {"numbers": numbers, "read": read}[sys.argv[1]]()

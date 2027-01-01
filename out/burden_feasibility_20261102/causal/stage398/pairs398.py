"""Stage 398, ADDENDUM_9.md: matched T1-FLAIR pairs of the turned-up scans, one straight-line layer.   pairs398.py      -> pairs.json"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
sys.path[:0] = [str(S), str(S.parent / "stage413"), str(S.parent / "stage302")]
import quiet398 as Q  # noqa: E402
import shared398 as H  # noqa: E402
import wide413 as W  # noqa: E402

KS, SCANS = (64, 128, 256, 512), {"T1": "t1_04", "FLAIR": "flair"}


def one(job):
    os.sched_setaffinity(0, range(os.cpu_count()))
    return W.read(job)


def tables(people):
    """scan -> (training people's turned-up numbers, the new people's, the new people's at natural size)."""
    out = {}
    for t, f in SCANS.items():
        at = Q.voxels(f)
        x, new = Q.flat(Q.OLD, "train", f, at)[people], Q.flat(Q.OLD, "test", f, at)
        p = Q.learn(x)
        m = p["mean"].astype(np.float32)
        a, b = ((y - m) @ p["patterns"].T for y in (x, new))
        out[t] = (a * p["weights"]).astype(float), (b * p["weights"]).astype(float), b[:, :max(KS)].astype(float)
    return out


def pairs(t, partner=None):
    a, b = t["T1"][0], t["FLAIR"][0]
    u, c, vt = np.linalg.svd(a.T @ (b if partner is None else b[partner]), full_matrices=False)
    left, right = t["T1"][1] @ u[:, :max(KS)], t["FLAIR"][1] @ vt[:max(KS)].T
    r = [float(np.corrcoef(left[:, q], right[:, q])[0, 1]) for q in range(max(KS))]
    return {"T1": left, "FLAIR": right}, r


if __name__ == "__main__":
    t0, (names, own), out, sets = time.time(), W.truth(), {}, {}
    with mp.get_context("spawn").Pool(5) as pool:
        full = tables(slice(None))
        sets["pairs, 2,000 people"], r = pairs(full)
        sets["pairs, partners shuffled"], q = pairs(full, np.random.default_rng([398, 9]).permutation(2000))
        sets["loudest patterns"] = {t: v[2] for t, v in full.items()}
        del full
        sets["pairs, 1,121 people"], s = pairs(tables(H.DRAWS["draw1"]))
        out["match in new people of pairs 1, 64, 128, 256, 512"] = {n: [round(x[i - 1], 3) for i in (1, *KS)] for n, x in (("2,000", r), ("shuffled", q), ("1,121", s))}
        print(f"{time.time() - t0:.0f} s", out, flush=True)
        jobs = [(n, k, t) for n in sets for k in KS for t in SCANS]
        for (n, k, t), v in zip(jobs, pool.imap(one, [(sets[n][t][:, :k], own) for n, k, t in jobs])):
            out.setdefault("reads", {})[f"{n}, {k}, {t}"] = v
            print(f"{time.time() - t0:.0f} s {n:26s} {k:4d} {t:5s} " + " ".join(f"{a} {b:.2f}" for a, b in zip(names, v)), flush=True)
            (S / "pairs.json").write_text(json.dumps({"names": names, **out}, indent=1) + "\n")
    print("PAIRS DONE")

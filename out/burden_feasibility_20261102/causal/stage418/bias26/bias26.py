"""Described only, no rule: the usual bias of stage 302's causal test (its tasks, estimator and gate, unchanged) with attempt 26's 512-number codes, seed 6, step 20,000.
    py26.sh bias26.py WORKERS      Simulated people. Every code alone, divided by its own spread as in effect302.block; 'given' = the code with the spot's true value beside it."""
import json
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C = S.parents[1]
sys.path[:0] = [str(C / "stage302")]
import effect302 as E  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

CODES = {"none": "none_6", "M-own": "own_6", "M-own-2": "own2_6", "M-other-2": "other2_6"}
if __name__ == "__main__":
    E.S8 = E.stage298()
    own = np.load(C.parent / "bank_causal_nofield_fixedpos_s302a/test_zc.npy").astype(np.float32)
    with np.load(C / "stage302/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_codebatch_predict0_c11_20k_s6.npz", allow_pickle=True) as b:
        z, noise = b["z_content"].astype(float), b["z_own"]   # stage 302's saved true values of the same 1,000 people
    assert np.array_equal(noise[:, 3], own[:, 3]), "other people"
    j = E.S8.J
    assert z.shape == (1000, 8) and .5 < np.corrcoef(z[:, j], z[:, 0])[0, 1] < .7
    E.FOLDS = tuple(KFold(5, shuffle=True, random_state=0).split(z))
    E.STUDIES = [E.S8.paired_task(z, t, E.FOLDS) for t in range(100)]
    E.DESIGNS = {}
    for name, file in CODES.items():
        with np.load(S.parent / f"m26/codes/{file}.npz") as h:
            for v, scan in enumerate(("T1", "FLAIR")):
                b = E.block(h["test"][v])
                E.DESIGNS[name, scan] = {"alone": (b, 0), "given": (np.c_[z[:, j], b], 1)}
    got = {}
    with threadpool_limits(limits=1), E._pool(z, int(sys.argv[1])) as pool:
        gate = E._gate(pool, 100, S)
        print(gate["text"], "gate passes" if gate["passes"] else "THE GATE FAILS", flush=True)
        for rows in pool.imap(E._task, range(100)):
            for cond, kind, name, scan, task, error, _ in rows:
                got.setdefault((name, scan, cond, kind), {})[task] = error
    x = {k: np.array([v[t] for t in range(100)]) for k, v in got.items()}
    draw = np.random.default_rng(302).integers(100, size=(10000, 100))
    ci = lambda d: f"{d.mean():+.3f} [{np.percentile(d[draw].mean(1), 2.5):+.3f}, {np.percentile(d[draw].mean(1), 97.5):+.3f}]"
    lines = [gate["text"]]
    for name in CODES:
        for scan in ("T1", "FLAIR"):
            lines.append(f"{name:9} {scan:5}: bias, spot a cause {ci(x[name, scan, 'on', 'alone'])}; not a cause {ci(x[name, scan, 'off', 'alone'])}; true spot given {ci(x[name, scan, 'on', 'given'])}; less than without the task {ci(x['none', scan, 'on', 'alone'] - x[name, scan, 'on', 'alone'])}")
    (S / "bias26.txt").write_text("\n".join(lines) + "\n")
    (S / "bias26.json").write_text(json.dumps({" | ".join(k): v.tolist() for k, v in x.items()}))
    print("\n".join(lines[1:]) + "\nBIAS DONE")

"""Stage 413's reader for wide codes, one for all (rules: RULES.md): the guard, then stage 326's reader (read326.read, one block), five folds within the 1,000 new people.

    python wide413.py check        the 11-number codes of stages 302 and 398, the 512 loudest patterns and shuffled people -> check413.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path[:0] = [str(S.parent / "stage326"), str(D)]
FLAT, FAR, BAR = 1e-6, 20.0, .40
OLD = str(S.parent / "stage302/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_nb1999_codebatch_predict0_c11_20k_s{}.npz")


def guarded(x):
    """People x numbers: numbers with almost no spread out, standardised, cut at 20, standardised again."""
    x = np.asarray(x, dtype=np.float64)
    x = x[:, x.std(0) > FLAT]
    x = np.clip((x - x.mean(0)) / x.std(0), -FAR, FAR)
    return (x - x.mean(0)) / x.std(0)


def read(job):
    """(numbers of the new people, own parts) -> R2 of every own part."""
    import read326
    from threadpoolctl import threadpool_limits
    x, own = job
    with threadpool_limits(limits=1):
        x = guarded(x)
        return [float(r) for r in read326.read(x, own, [x.shape[1]])]


def truth():
    with np.load(OLD.format(6), allow_pickle=True) as b:
        return json.loads(str(b["meta"]))["content_factor_names"], b["z_own"].astype(float)


def check():
    names, own = truth()
    jobs, was = {}, {}
    past = json.loads((S.parent / "stage302/run/scores_wr.json").read_text())["rows"]
    new = json.loads((S.parent / "stage398/scores.json").read_text())
    rows = new.get("rows", {})
    for s in range(6, 11):
        for k in ("old", "new"):
            with np.load(S.parent / f"stage398/bundles/codes_{k}_{s}.npz") as z:
                for v, t in enumerate(("T1", "FLAIR")):
                    jobs[k, s, t] = z["test"][v], own
                    if k == "old":
                        was[k, s, t] = past[f"wr_s{s}"][t]["r2"]
                    elif rows:
                        was[k, s, t] = rows[f"new_{s}"][t]["r2"]
    with np.load(S.parent / "stage398/loud.npz") as z:
        shape = {v: z[v].shape for v in ("T1", "FLAIR")}
        for t, v in zip(("T1", "FLAIR"), ("T1", "FLAIR")):
            jobs["512 patterns", 0, t] = z[v][:, :512], own
            jobs["512 patterns, shuffled people", 0, t] = z[v][:, :512], own[np.random.default_rng(413).permutation(len(own))]
    with ProcessPoolExecutor(6) as pool:
        got = dict(zip(jobs, pool.map(read, jobs.values())))
    print("names", names, "patterns", shape)
    for k, r in got.items():
        print(*k, " ".join(f"{n} {x:.2f}" for n, x in zip(names, r)), "| before:", " ".join(f"{x:.2f}" for x in was[k]) if k in was else "-")
    (S / "check413.json").write_text(json.dumps({"names": names, "reads": {" ".join(map(str, k)): r for k, r in got.items()}, "before": {" ".join(map(str, k)): r for k, r in was.items()}}, indent=1) + "\n")


if __name__ == "__main__":
    check()

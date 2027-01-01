"""Attempt 31a's reading (RULES_attempt31.md), with stage 413's reader.   py26.sh score31.py codes | read"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
M, C, D = S.parent / "m26", S.parents[1], S.parents[2]
sys.path.insert(0, str(C / "stage267"))
if sys.argv[1] == "codes":
    import warm

    assert Path(warm.__file__).parent.name == "stage267"
sys.path[:0] = [str(C / f"stage{k}") for k in (277, 413, 398, 302, 296, 414, 326)] + [str(M)]
import score26b as B  # noqa: E402

RUN = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_still31_secondown418_nb1999_codebatch_predict0_c512_20k_s6"
STEPS, SCANS = range(1250, 20001, 1250), ("T1", "FLAIR")


def codes():
    import score398 as P
    if not (D / "logs" / f"{RUN}.log").read_text().strip().endswith("DONE"):
        raise SystemExit("not ended")
    P.course(D / "runs" / RUN, S / "still_6_course.npz", steps=STEPS)


def read():
    W = B.W
    names, own = W.truth()
    i, style = names.index("spot"), np.load(M / "styles.npz")["style"]
    style = np.stack([np.clip(style[..., 0], -1, 1), np.clip(style[..., 1], -1, 1), np.abs(style[..., 2])], -1)
    old = json.loads((M / "cache26b.json").read_text())
    start = [json.loads((D / "runs" / r / "report.json").read_text())["history"][0]["test"] for r in (RUN, B.name("none", 6))]
    flat = lambda x: [q for v in x.values() for q in flat(v)] if isinstance(x, dict) else [float(q) for q in x] if isinstance(x, list) else [float(x)]
    if np.abs(np.subtract(*map(flat, start))).max() > .005:
        raise SystemExit("A CHECK FAILS: another start than the network without the task")
    errors = {int(k): v for k, v in json.loads((D / "runs" / f"{RUN}.errors.json").read_text()).items()}
    low, jobs = min(errors, key=lambda k: sum(errors[k])), {}
    with np.load(S / "still_6_course.npz") as h:
        if not all(np.isfinite(h[k]).all() for k in h.files):
            raise SystemExit("A CHECK FAILS: not finite")
        for q in STEPS:
            x = h[f"test_{q}"]
            jobs["match", q] = "step", x
            for v, t in enumerate(SCANS):
                jobs[q, t] = "r", x[v], own if q in (20000, low) else own[:, [i]]
        for v, t in enumerate(SCANS):
            jobs["style", t] = "r", h["test_20000"][v], style[:, v]
    with ProcessPoolExecutor(4) as pool:
        got = dict(zip(jobs, pool.map(B.one, jobs.values())))
    r = lambda q: np.array([got[q, t] for t in SCANS])
    none = np.array([old[f"none 6 own {t}"] for t in SCANS])
    home = {int(a): (b, c) for a, b, c in re.findall(r"^second task on 400 training people, step (\d+): error T1 ([\d.]+) FLAIR ([\d.]+)", (D / "logs" / f"{RUN}.log").read_text(), re.M)}
    last, rest = r(20000), [j for j in range(8) if j != i]
    fall = (none - last).mean(0)
    bad = [names[j] for j in rest if fall[j] > .05]
    lines = [f"RULE 31a, seed 6, step 20,000: spot T1 {last[0, i]:.3f}, FLAIR {last[1, i]:.3f}: " + ("REACHES .40 FROM BOTH" if last[:, i].min() >= .40 else "BELOW .40: STOP") + "; " + ("no harm" if not bad else "HARM: " + ", ".join(bad)) + "; falls " + " ".join(f"{names[j]} {fall[j]:+.3f}" for j in rest),
             f"PREDICTION (T1 .30 or more): {'HOLDS' if last[0, i] >= .30 else 'FAILS'}",
             *(f"step {q}: {t}: " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, r(q)[v])) for q in dict.fromkeys((20000, low)) for v, t in enumerate(SCANS)),
             f"own style (gain, offset, noise): T1 {np.round(got['style', 'T1'], 2).tolist()} FLAIR {np.round(got['style', 'FLAIR'], 2).tolist()}", f"lowest error outside at step {low}"]
    spot = lambda q: r(q)[:, i if q in (20000, low) else 0]
    lines += [f"step {q:>6,}: spot {spot(q)[0]:.2f}, {spot(q)[1]:.2f} | error outside {errors[q][0]:.3f}, {errors[q][1]:.3f}; training people {home[q][0]}, {home[q][1]} | held-out match loss {got['match', q][0]:.3f}, right of 32 {got['match', q][1]:.3f}, of 1,000 {got['match', q][2]:.3f}" for q in STEPS]
    (S / "read31a.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nREAD DONE", flush=True)


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()

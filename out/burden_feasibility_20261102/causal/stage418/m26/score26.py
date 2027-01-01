"""Stage 418, attempt 26: the reading (rules: RULES_26.md), with stage 413's reader and functions.
  python score26.py codes           the codes of finished networks (card)
  python score26.py read            reads.json, read.txt"""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D, ROOT = S.parents[1], S.parents[2], S.parents[4]
sys.path[:0] = [str(C / f"stage{k}") for k in (267, 277, 413, 398, 302, 296, 414, 326)]
import wide413 as W  # noqa: E402

SCANS, STEPS, SEEDS = ("T1", "FLAIR"), range(2000, 20001, 2000), (6, 7, 8)
KINDS = {"none": "as drawn", "own": "M-own", "other": "M-other"}
name = lambda k, s: "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_" + ("" if k == "none" else f"second{k}418_") + f"nb1999_codebatch_predict0_c512_20k_s{s}"
done = lambda k, s: (D / "logs" / f"{name(k, s)}.log").exists() and (D / "logs" / f"{name(k, s)}.log").read_text().strip().endswith("DONE")


def codes():
    import warm   # stage 267's, before another folder with a warm.py comes in front
    assert Path(warm.__file__).parent.name == "stage267"
    import score398 as P
    (S / "codes").mkdir(exist_ok=True)
    for k in KINDS:
        for s in SEEDS:
            if done(k, s):
                P.codes_of(D / "runs" / name(k, s), S / f"codes/{k}_{s}.npz"), P.course(D / "runs" / name(k, s), S / f"codes/{k}_{s}_course.npz")
                print("codes of", k, s, flush=True)


def one(job):
    import os
    os.sched_setaffinity(0, range(os.cpu_count()))
    if job[0] == "matching":
        import score398 as P
        return P.matching(*job[1:])
    return W.read(job[1:])


def read():
    names, own = W.truth()
    style = np.load(S / "styles.npz")["style"]   # people, scans, (gain, offset, noise)
    style = np.stack([np.clip(style[..., 0], -1, 1), np.clip(style[..., 1], -1, 1), np.abs(style[..., 2])], -1)   # what the renderer makes of them
    jobs, start = {}, {}
    for k in KINDS:
        for s in SEEDS:
            if not (S / f"codes/{k}_{s}_course.npz").exists():
                continue
            start[k, s] = json.loads((D / "runs" / name(k, s) / "report.json").read_text())["history"][0]["test"]
            with np.load(S / f"codes/{k}_{s}.npz") as z, np.load(S / f"codes/{k}_{s}_course.npz") as h:
                a, b = z["train"], z["test"]
                if not (np.isfinite(a).all() and np.isfinite(b).all()):
                    raise SystemExit(f"A CHECK FAILS: {k} {s} is not finite")
                jobs[k, s, "match", ""] = "matching", a, b
                for v, t in enumerate(SCANS):
                    jobs[k, s, "own", t], jobs[k, s, "style", t], jobs[k, s, "style of the other scan", t] = ("r", b[v], own), ("r", b[v], style[:, v]), ("r", b[v], style[:, 1 - v])
                    for q in STEPS:
                        jobs[k, s, q, t] = "r", h[f"test_{q}"][v], own[:, [names.index("spot")]]
    flat = lambda x: [q for v in x.values() for q in flat(v)] if isinstance(x, dict) else [float(q) for q in x] if isinstance(x, list) else [float(x)]
    for s in SEEDS:   # the trainer's own readings of 400 people before the first step
        have = [flat(start[k, s]) for k in KINDS if (k, s) in start]
        if any(len(h) != len(have[0]) or np.abs(np.subtract(h, have[0])).max() > .005 for h in have):
            raise SystemExit(f"A CHECK FAILS: seed {s} starts at other readings")
    with ProcessPoolExecutor(6) as pool:
        got = dict(zip(jobs, pool.map(one, jobs.values())))
    i, rest = names.index("spot"), [j for j, n in enumerate(names) if n != "spot"]
    r = lambda k, s, w: np.array([got[k, s, w, t] for t in SCANS])
    lines, words = [], {}
    for k in KINDS:
        for s in SEEDS:
            if (k, s) not in start:
                continue
            m = r(k, s, "own")
            lines += [f"{KINDS[k]}, seed {s}: " + "; ".join(f"{t} " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, m[v])) for v, t in enumerate(SCANS)),
                      f"  own style (gain, offset, noise) T1 {np.round(r(k, s, 'style')[0], 2).tolist()} FLAIR {np.round(r(k, s, 'style')[1], 2).tolist()}; the other scan's {r(k, s, 'style of the other scan').mean():.3f}; right partner of 32, new people {got[k, s, 'match', '']['right of 32, new people']:.3f}",
                      "  the spot by step, weaker scan: " + " ".join(f"{q // 1000}k {min(got[k, s, q, t][0] for t in SCANS):.2f}" for q in STEPS)]
            lines += ["  " + x for x in re.findall(r"^second task on unmoved scans, (.*)$", (D / "logs" / f"{name(k, s)}.log").read_text(), re.M)]
    for k in ("own", "other"):
        have = [s for s in SEEDS if (k, s) in start]
        if not have:
            continue
        spot = {s: r(k, s, "own")[:, i] for s in have}
        holds = [bool(x.min() >= W.BAR) for x in spot.values()]
        stopped = bool((spot[6] < .20).all()) if 6 in spot else False
        words[f"{KINDS[k]}, 1"] = "seed 6 below .20 from both scans: the other seeds are not trained" if stopped else f"{sum(holds)} of {len(holds)} read (of 3): " + (("HOLDS THE SPOT" if sum(holds) == 3 else "IN PART" if sum(holds) == 2 else "DOES NOT HOLD IT") if len(have) == 3 else "open")
        pairs = [s for s in have if ("none", s) in start]
        if pairs:
            fall = np.mean([r("none", s, "own") - r(k, s, "own") for s in pairs], (0, 1))
            bad = [names[j] for j in rest if fall[j] > .05]
            words[f"{KINDS[k]}, 2"] = ("NO HARM" if not bad else "HARM: " + ", ".join(bad)) + "; falls " + " ".join(f"{names[j]} {fall[j]:+.3f}" for j in rest) + f" ({len(pairs)} seeds)"
    both = [s for s in SEEDS if ("own", s) in start and ("other", s) in start]
    if both:
        d = [float((r("own", s, "style") - r("other", s, "style")).mean()) for s in both]
        words["3"] = (("HOLDS" if np.mean(d) >= .05 and min(d) > 0 else "NOT SHOWN") if len(both) == 3 else "open") + f": own style read {np.mean(d):.3f} worse from M-other; by seed {np.round(d, 3).tolist()}"
    lines += [""] + [f"RULE {k}: {v}" for k, v in words.items()]
    (S / "reads.json").write_text(json.dumps({"names": names, "words": words, "reads": {" ".join(map(str, k)): v for k, v in got.items()}}, indent=1) + "\n")
    (S / "read.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()

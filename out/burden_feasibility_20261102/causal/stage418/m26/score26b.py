"""Stage 418, attempt 26: the reading (rules: RULES_26.md), with stage 413's reader and functions.
  python score26b.py codes           the codes of finished networks (card)
  python score26b.py read            reads26b.json, read26b.txt"""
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
KINDS = {"none": "as drawn", "own": "M-own", "own2": "M-own-2", "other2": "M-other-2"}   # AMENDMENT_26b.md; M-other was stopped
name = lambda k, s: "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_" + ("" if k == "none" else "second%s418_" % k if k[-1] != "2" else "moved26b_second%s418_" % k[:-1]) + f"nb1999_codebatch_predict0_c512_20k_s{s}"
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


def nearest(a, b):
    """stage 413's match413.py: the right partner of all 1,000."""
    z = [(x - x.mean(0)) / (x.std(0) + 1e-6) for x in (a, b)]
    z = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in z]
    s = z[0] @ z[1].T
    return float(((s.argmax(1) == np.arange(len(s))).mean() + (s.argmax(0) == np.arange(len(s))).mean()) / 2)


def one(job):
    import os
    os.sched_setaffinity(0, range(os.cpu_count()))
    if job[0] == "matching":
        import score398 as P
        return P.matching(*job[1:])
    if job[0] == "step":
        import score398 as P
        m = P.matching(job[1], job[1])
        return [m["held-out loss"], m["right of 32, new people"], nearest(*job[1].astype(float))]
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
                for q in STEPS:
                    jobs[k, s, "match at", q] = "step", h[f"test_{q}"]
                for v, t in enumerate(SCANS):
                    jobs[k, s, "own", t], jobs[k, s, "style", t], jobs[k, s, "style of the other scan", t] = ("r", b[v], own), ("r", b[v], style[:, v]), ("r", b[v], style[:, 1 - v])
                    for q in STEPS:
                        jobs[k, s, q, t] = "r", h[f"test_{q}"][v], own[:, [names.index("spot")]]
    flat = lambda x: [q for v in x.values() for q in flat(v)] if isinstance(x, dict) else [float(q) for q in x] if isinstance(x, list) else [float(x)]
    for s in SEEDS:   # the trainer's own readings of 400 people before the first step
        have = [flat(start[k, s]) for k in KINDS if (k, s) in start]
        if any(len(h) != len(have[0]) or np.abs(np.subtract(h, have[0])).max() > .005 for h in have):
            raise SystemExit(f"A CHECK FAILS: seed {s} starts at other readings")
    file = S / "cache26b.json"   # answers of networks that were read before; a network's codes never change once made
    cache = json.loads(file.read_text()) if file.exists() else {}
    key = lambda k: " ".join(map(str, k))
    with ProcessPoolExecutor(6) as pool:
        for k, v in {k: pool.submit(one, j) for k, j in jobs.items() if key(k) not in cache}.items():
            cache[key(k)] = v.result()
            file.write_text(json.dumps(cache, default=lambda x: np.asarray(x).tolist()))
    got = {k: cache[key(k)] for k in jobs}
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
                      *(f"  step {q:,}: held-out loss {got[k, s, 'match at', q][0]:.4f}, right of 32 {got[k, s, 'match at', q][1]:.4f}, of 1,000 {got[k, s, 'match at', q][2]:.3f} | spot T1 {got[k, s, q, 'T1'][0]:.2f} FLAIR {got[k, s, q, 'FLAIR'][0]:.2f}" for q in (2000, 4000, 8000, 12000, 16000, 20000))]
            lines += ["  " + x for x in re.findall(r"^second task on unmoved scans, (.*)$", (D / "logs" / f"{name(k, s)}.log").read_text(), re.M)]
    for k in ("own", "own2", "other2"):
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
    both = [s for s in SEEDS if ("own2", s) in start and ("other2", s) in start]
    if both:
        d = [float((r("own2", s, "style") - r("other2", s, "style")).mean()) for s in both]
        words["3"] = (("HOLDS" if np.mean(d) >= .05 and min(d) > 0 else "NOT SHOWN") if len(both) == 3 else "open") + f": own style read {np.mean(d):.3f} worse from M-other-2; by seed {np.round(d, 3).tolist()}"
    first = {k: float(r(k, 6, "own")[:, i].min()) for k in ("other2", "own2", "own") if (k, 6) in start}
    if len(first) == 3:   # AMENDMENT_26b.md, 4 and 5
        best = next(k for k in first if first[k] >= max(first.values()) - .03)
        words["4"] = "weaker scan at seed 6: " + ", ".join(f"{KINDS[k]} {x:.3f}" for k, x in first.items()) + (f"; seeds 7 and 8 of {KINDS[best]}" if max(first.values()) >= W.BAR else "; none reaches the bar: M-turned-up")
    lines += [""] + [f"RULE {k}: {v}" for k, v in words.items()]
    (S / "reads26b.json").write_text(json.dumps({"names": names, "words": words, "reads": {" ".join(map(str, k)): v for k, v in got.items()}}, indent=1) + "\n")
    (S / "read26b.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()

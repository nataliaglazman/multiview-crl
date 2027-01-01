"""Stage 326, described only (NOTES.md, "Why the estimate with the whole-brain code alone is so far off"): rule 4's estimate over training. Its studies,
estimator and scaling (effect326.py) with the whole-brain codes at several steps, 11 and 128 units, both kinds of batches, and with this stage's pair
of regions (g01, g09, look-alike batches, step 50,000) beside some of them. Seeds 6-10, 100 studies, T1 and FLAIR. From the repository root:

    python causal/stage326/course_effect326.py WORKERS        -> course/effect_course.txt, .json

"spot on": the spot confounds treatment and outcome, like the other seven factors; "spot off": only the other seven do. An error is the mean of the
estimated effect minus the true one; its interval is stage 302's paired bootstrap over seeds and studies."""

import json
import multiprocessing as mp
import sys

import numpy as np

import effect326 as F
import preview326 as V

L, E, S8 = V.L, F.E, F.S8
TASKS, VIEWS = 100, ("T1", "FLAIR")
ALONE = [("alike", 11, k) for k in (10000, 20000, 30000, 40000, 50000)]
ALONE += [("random", 11, k) for k in (20000, 50000)] + [(kind, 128, k) for kind in ("alike", "random") for k in (20000, 50000)]
BESIDE = [("alike", 11, 20000), ("alike", 128, 20000), ("alike", 128, 50000)]
SHUFFLED = [BESIDE[0], BESIDE[2]]
name = lambda c: f"{c[1]} units, {c[0]}, step {c[2]:,}"


def designs(codes, main):
    out = {}
    for s in L.FIVE:
        order = np.random.default_rng(E.BOOT_SEED + s).permutation(1000)
        for v, view in enumerate(VIEWS):
            whole = {c: codes(L.run_name(V.TAG, c[0], c[1], s), c[2])[v] for c in ALONE}
            pair = V.parts(codes, main, s, v, "pair")
            cell = {name(c): E.block(w) for c, w in whole.items()}
            cell |= {name(c) + " + pair": F.P.joined(whole[c], pair) for c in BESIDE}
            cell |= {name(c) + " + pair, shuffled": F.P.joined(whole[c], [p[order] for p in pair]) for c in SHUFFLED}
            cell["pair alone"] = np.hstack([E.block(p) for p in pair])
            out[s, view] = {k: (x, 0) for k, x in cell.items()}
    return out


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    names, _, value, codes, main = V.load()
    F.prepare(value, names.index("spot"), TASKS)
    F.DESIGNS = designs(codes, main)
    kinds, got = list(next(iter(F.DESIGNS.values()))), {}
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(int(sys.argv[1])) as pool:
        for i, rows in enumerate(pool.imap_unordered(F._task, range(TASKS)), 1):
            for key, kind, seed, view, task, error in rows:
                got[key, kind, view, seed, task] = error
            if i % 10 == 0:
                print(f"{i} of {TASKS} studies", flush=True)
    boot = E.weights(len(L.FIVE), TASKS)
    cell = lambda key, kind, view: np.array([[got[key, kind, view, s, t] for t in range(TASKS)] for s in L.FIVE])
    lines, report = ["Stage 326, the estimate's error (true effect 1) with each code as the only adjustment; mean [95% interval], T1 | FLAIR; seeds 6-10, 100 studies. No rule is read.",
                     f"  {'':38s}{'spot off (the other seven confound)':44s}{'spot on (all eight confound)':44s}the spot's own part (on - off)"], {}
    for kind in kinds:
        x = {(key, view): cell(key, kind, view) for key in ("on", "off") for view in VIEWS}
        report[kind] = {view: {"off": E.interval(x["off", view], boot), "on": E.interval(x["on", view], boot), "own": E.interval(x["on", view] - x["off", view], boot)} for view in VIEWS}
        show = lambda what: " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*report[kind][view][what]) for view in VIEWS)
        lines.append(f"  {kind:38s}{show('off'):52s}{show('on'):52s}{show('own')}")
    (V.HERE / "course" / "effect_course.json").write_text(json.dumps(report, indent=1) + "\n")
    (V.HERE / "course" / "effect_course.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

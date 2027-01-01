"""Stage 341, step 2: the training calls, then its rules (NOTES.md).

    python step2_341.py short     A, B and C (63 runs), going on to 100,000 steps where a setting is still climbing
    python step2_341.py long      D (20 runs to 600,000 steps)
    python step2_341.py read      -> out/rules2.txt, out/rules2.json (what is finished so far)
"""
import json
import subprocess
import sys

import numpy as np

import rules341 as U
import run341 as R
from pilot341 import FACTORS

OLD = [str(R.OLD / "train332.py"), "--goal"]
AE = [str(R.HERE / "train341.py")]
SHORT = {   # folder: (script and options, set, seeds, the factors that are read, the folder of the twins)
    **{f"similar_{s}": ([*OLD, "match", "--batches", "similar"], s, "1-10", f, f"labels_{s}") for s, f in (("full", FACTORS), ("disc02", ("disc",)), ("stripes02", ("stripes",)))},
    **{f"wide_{s}": ([*AE, "--units", "64"], s, "1-5", f, f"labels_{s}") for s, f in (("full", ("disc", "stripes")), ("disc10", ("disc",)))},
    "quarter_labels_disc02": ([*OLD, "labels", "--batches", "random", "--quarter"], "disc02", "1-3", (), None),
    "quarter_match_disc02": ([*OLD, "match", "--batches", "random", "--quarter"], "disc02", "1-10", ("disc",), "quarter_labels_disc02"),
    "quarter_rebuild_disc10": ([*AE, "--quarter"], "disc10", "1-10", ("disc",), "quarter_labels_disc02"),
}
LONG = {f"long_{s}": s for s in ("match_disc02", "match_stripes02", "rebuild_disc10", "rebuild_stripes10")}


def run(name, steps, command):
    if not R.finished(name, steps):
        subprocess.run([sys.executable, *command, "--steps", str(steps), "--device", "cuda", "--out", str(R.RUNS / name)], check=True)
        print("DONE", name, flush=True)
    R.read(name)


def load(name):
    d = np.load(R.RUNS / name / "reads.npz")
    return {int(s): r for s, r in zip(d["steps"], d["r2"])}


def word(by_step, twins):
    """Rule 1 for ten runs; for five: held from 4, missed up to 1."""
    n = len(by_step[0])
    if n == 10:
        return U.setting(by_step, twins)
    assert n == 5
    said, count, length = U.setting({s: np.concatenate([r, r]) for s, r in by_step.items()}, twins)   # each run twice: 8 and 2 of 10 are 4 and 1 of 5
    return said, count // 2, length


def words(name):
    _, _, _, factors, twins = SHORT[name]
    got, t = load(name), load(twins)[50000]
    return {f: word({s: r[:, :, FACTORS.index(f)] for s, r in got.items()}, t[:, :, FACTORS.index(f)]) for f in factors}


def late(by_step):
    """Rule D. by_step: step -> reads of the five codes, run x look."""
    counts = {s: U.held(by_step[s]) for s in (300000, 600000)}
    if max(counts.values()) >= 4:
        said = "late"
    elif max(counts.values()) <= 1 and U.median(by_step[600000]) - U.median(by_step[500000]) < U.CLIMB:
        said = "lost, as far as we can see"
    else:
        said = "not settled"
    first = next((s for s in sorted(by_step) if U.median(by_step[s]) >= U.HOLD), None)
    return said, counts, first


def fell(name):
    d, about = np.load(R.RUNS / name / "run.npz"), json.loads((R.RUNS / name / "run.json").read_text())
    down = float((d["losses"][:, -10:].mean(1) / d["losses"][:, 0]).max())
    return down, bool(down <= .60 and d["steps"][-1] == about["steps"])


def read():
    L, out = [], {}
    ready = [n for n in (*SHORT, *LONG) if (R.RUNS / n / "reads.npz").exists() and R.finished(n, 600_000 if n in LONG else 50_000)]
    for n in ready:
        down, good = fell(n)
        L.append(f"  {n:26s} loss at the end / at first at most {down:.3f} {'ok' if good else 'FAIL'}")
    said = {n: words(n) for n in ready if n in SHORT and SHORT[n][3] and SHORT[n][4]}
    show = lambda n, f: "{0} ({1} runs hold it, {2} steps; median {3:.2f})".format(*said[n][f], U.median(load(n)[said[n][f][2]][:, :, FACTORS.index(f)]))
    if all(f"similar_{s}" in said for s in ("full", "disc02", "stripes02")):
        full = all(x[0] == "held" for x in said["similar_full"].values())
        L.append(f"A. similar batches, full strength, all eight held: {full} (" + ", ".join(f"{f} {x[1]}" for f, x in said["similar_full"].items()) + ")")
        for f in ("disc", "stripes"):
            w = said[f"similar_{f}02"][f][0]
            v = "similar batches bring it back" if w == "held" else "missed even with similar batches" if w == "missed" and full else w
            L.append(f"   {f} x 0.02: {show(f'similar_{f}02', f)} -> {v}")
    if all(f"wide_{s}" in said for s in ("full", "disc10")):
        a, b = said["wide_full"]["disc"][0], said["wide_disc10"]["disc"][0]
        v = "with more room it keeps a clear disc and misses a faint one: faintness is the reason" if (a, b) == ("held", "missed") else "the width was the reason" if a == b == "held" else "not settled"
        L += [f"B. wider autoencoder, disc: full {show('wide_full', 'disc')}; x 0.1 {show('wide_disc10', 'disc')} -> {v}", f"   stripes, full strength: {show('wide_full', 'stripes')}"]
    for n, label in (("quarter_match_disc02", "contrastive, disc x 0.02"), ("quarter_rebuild_disc10", "autoencoder, disc x 0.1")):
        if n in said:
            w = said[n]["disc"][0]
            L.append(f"C. one quarter, {label}: {show(n, 'disc')} -> " + {"held": "the quarter brings it back", "missed": "the quarter does not bring it back"}.get(w, w))
    for n, source in LONG.items():
        if n in ready:
            f = source.split("_")[1][:-2]
            by = {s: r[:, :, FACTORS.index(f)] for s, r in load(n).items()}
            w, counts, first = late(by)
            L.append(f"D. {source}: {w}; hold it at 300,000: {counts[300000]} of 5, at 600,000: {counts[600000]}; the median passes .40 first at {first}; course " + " ".join(f"{s // 1000}k {U.median(by[s]):.2f}" for s in sorted(by) if s >= 50000 and s % 50000 == 0))
            out[n] = dict(word=w, counts=counts, first=first)
    out |= {n: {f: list(x) for f, x in w.items()} for n, w in said.items()}
    (R.HERE / "out/rules2.txt").write_text("\n".join(L) + "\n")
    (R.HERE / "out/rules2.json").write_text(json.dumps(out, indent=1))
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "short":
        for name, (command, s, seeds, _, _) in SHORT.items():
            run(name, 50_000, [*command, "--set", s, "--seeds", seeds])
        for name, (command, s, seeds, factors, twins) in SHORT.items():
            if factors and any(x[0] == "still climbing" for x in words(name).values()):
                run(name, 100_000, [*command, "--set", s, "--seeds", seeds])
    if sys.argv[1] == "long":
        for name, source in LONG.items():
            run(name, 600_000, [str(R.HERE / "long341.py"), source])
    read()

"""Stage 326, described only: rule 1's last ten codes (whole brain, 11 units, seeds 11-15, both kinds of batches) read by the second reader of
check_first326.py, which shares no code with read326.py: the spot, sulcal width beside it (to show that the reader works on these codes), and the
spot with the people shuffled. On the CPU; from the repository root:

    python causal/stage326/check_rule1.py            -> course/rule1_check.txt"""

from concurrent.futures import ProcessPoolExecutor

import check_first326 as C  # sets one thread per process before numpy starts
import numpy as np

L, SEEDS, STEPS = C.L, range(11, 16), (20000, 50000)


def job(args):
    label, x, y = args
    return label, C.read(x, y)


if __name__ == "__main__":
    names, own, _ = L.Q.people(L.D / f"bank_causal_nofield_fixedpos_{C.TAG}")
    codes = L.Codes(L.HERE / "bundles", own, names)
    y = {"the spot": own[:, names.index("spot")], "sulcal width": own[:, names.index("sulcal")]}
    y["the spot, people shuffled"] = np.random.default_rng(1).permutation(y["the spot"])
    jobs = [((f, kind, step, s, v), x, y[f]) for kind in L.R.KINDS for s in SEEDS for step in STEPS for f in y
            if f == "the spot" or step == STEPS[-1] for v, x in enumerate(codes(L.run_name(C.TAG, kind, 11, s), step))]
    with ProcessPoolExecutor(5) as pool:
        got = dict(pool.map(job, jobs))
    lines = [f"Whole-brain codes of 11 units, seeds {SEEDS[0]}-{SEEDS[-1]}, by a second reader (out-of-fold R2, lower of T1 and FLAIR; shuffled: the higher)"]
    for kind in L.R.KINDS:
        for f in y:
            for step in STEPS if f == "the spot" else STEPS[-1:]:
                pick = max if "shuffled" in f else min
                lines.append(f"  {kind:7s}{f:27s}step {step:6,}: " + " ".join(f"{pick(got[f, kind, step, s, v] for v in (0, 1)):5.2f}" for s in SEEDS))
    (L.HERE / "course" / "rule1_check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

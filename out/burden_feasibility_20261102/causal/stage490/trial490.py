"""Rehearsal: made-up people and codes in the place of the real ones; the true answers are known.   python trial490.py FOLDER wrong|holds
wrong: quiet content that both scan types show with noise of their own (share .6), and the measures hang on it. holds: the quiet content of T1 and FLAIR has nothing in common, and the measures hang on the loud shared content,
of which remains stay in the left-over."""
import sys
from pathlib import Path

import numpy as np

O, case, r = Path(sys.argv[1]), sys.argv[2], np.random.default_rng(1490)
for d in ("split", "parts", "strength", "again", "logs", "tmp"):
    (O / d).mkdir(parents=True, exist_ok=True)
import labels490 as B  # noqa: E402

n = 500  # fewer than in the study, so that a rehearsal takes a minute
held = np.zeros(n, bool)
held[r.permutation(n)[:180]] = True
Q = 30
loud, quiet, e = r.normal(size=(n, 25)), r.normal(size=(n, Q)), r.normal(size=(2, n, Q))
share = .6 if case == "wrong" else 0.0
faint = [share**.5 * quiet + (1 - share) ** .5 * q for q in e]
from_ = quiet if case == "wrong" else loud
own = from_ @ r.normal(size=(from_.shape[1], 253)) / from_.shape[1] ** .5 + .6 * r.normal(size=(n, 253))
y = loud[:, :6] @ r.normal(size=(6, 253)) * .3 + own
own, y = own / own[~held].std(0), y / y[~held].std(0)
np.savez(O / "trial_people.npz", y=y, own=own, held=held)
np.savez(O / "scanner.npz", model=r.choice(["Siemens a", "Siemens b", "GE c", "Philips d", "Philips rare"], n, p=[.4, .25, .2, .145, .005]))
code = np.empty((len(B.POOL), 2, n, 512), np.float32)
for i in range(len(B.POOL)):
    turn = r.normal(size=(25 + Q, 512)) / (25 + Q) ** .5
    for v in range(2):
        mix = turn if B.POOL[i] in B.NETS else r.normal(size=(25 + Q, 512)) / (25 + Q) ** .5  # the paper's networks: number j means the same in both codes
        code[i, v] = np.hstack([(loud + .15 * r.normal(size=loud.shape)) * 1.5, faint[v] * .7]) @ mix + .1 * r.normal(size=(n, 512))
np.save(O / "codes.npy", code)
print("MADE-UP PEOPLE READY", case)

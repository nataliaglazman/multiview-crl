"""Stage 354, looked at again (26 Dec 2026, after the result; the user: "okay evaluate this again. does the way you ran the analysis make sense"). Made-up codes only.
A: does the "new people" left-over share stay an upper limit when the T1-FLAIR match is memorised in training?  B: how low could the ruled ratio go at the plain agreement we already knew?"""
import re
from pathlib import Path

import numpy as np

import seed_stability as S
import split354 as P

text = Path("trial354.py").read_text()
N, NEW, D = 1121, 431, 40
counts = S.counts_of
S.counts_of = lambda n, boot=50, seed=S.BOOT_SEED: counts(n, boot, seed)
exec(re.search(r"def made\(.*?return out\n", text, re.S).group(0))


def show(name, codes, modes=("new", "inside new")):
    d = P.summed(P.split(codes, N, modes)[0], tuple(codes), modes)[0]
    for m in modes:
        o = d[m]
        print(f"{name} | {m}: plain {o['Y']['by variance']['raw'][0]:.3f}, ratio {o['S']['by variance']['ratio'][0]:.3f}, left-over share {o['pieces']['left-over share'][0]:.3f}, equal noise {o['scan-specific, equal noise'][0]:.3f}", flush=True)


for w in (0.1, 0.2):
    show(f"A  one scan's own {w}, match exact in training, not in new people", made(20, 0, w, True))
    show(f"A  one scan's own {w}, in everyone", made(21, 0, w))
for w in (0.1, 0.4):
    show(f"B  the run's own .015 (plain .97), one scan's own {w}", made(22, 0.015, w), ("new",))

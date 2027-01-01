"""Rule 9's comparison alone, with score34's reader: the autoencoders with 512 numbers at step 20,000."""
import sys
from concurrent.futures import ProcessPoolExecutor
sys.argv = ["score34.py", "quick"]
import score34 as Q
import numpy as np
names, own = Q.W.truth(); jobs = {}
for k in list(Q.KINDS)[2:5]:
    with np.load(Q.kept(k, 6)) as h:
        jobs |= {(k, t): (h["test_20000"][v], own) for v, t in enumerate(Q.SCANS)}
with ProcessPoolExecutor(6) as pool:
    for (k, t), (r, _, _) in zip(jobs, pool.map(Q.told, jobs.values())):
        print(k, t, " ".join(f"{n} {x:.3f}" for n, x in zip(names, r)), flush=True)

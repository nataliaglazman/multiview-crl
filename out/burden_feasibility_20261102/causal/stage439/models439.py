"""Stage 439, follow-up: scanner model (T1 header) of the training people whose scans are here -> local/models.npz on this PC. Prints counts only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from adni439 import L, ids
from scanners439 import person

if __name__ == "__main__":
    who, _ = ids()
    rows = np.load(L / "scan_rows.npy")
    rows = rows[rows < len(who[0])]
    with ProcessPoolExecutor(3) as p:
        got = list(p.map(person, who[0][rows], chunksize=8))
    model = np.array([" ".join(o["t1"][:2]) if "t1" in o else "" for o, _ in got])
    np.savez(L / "models.npz", rows=rows, model=model)
    print(len(rows), "people;", Counter(model.tolist()).most_common(30), flush=True)

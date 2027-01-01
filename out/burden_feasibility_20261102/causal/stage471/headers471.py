"""Stage 471: scanner maker and model (T1 and FLAIR header) of the 982 reading people -> /data/natalia/stage471/headers.npz. Prints counts only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import look471 as L
import adni439
from scanners439 import person

if __name__ == "__main__":
    who, (p, _) = np.concatenate(adni439.ids()[0]), L.rows_of()
    with ProcessPoolExecutor(6) as pool:
        got = list(pool.map(person, who[p["rows"]], chunksize=8))
    out = {v: np.array([" ".join(o[v][:2]) if v in o else "" for o, _ in got]) for v in ("t1", "flair")}
    np.savez(L.O / "headers.npz", rows=p["rows"], **out)
    held = p["held"]
    maker = lambda x: Counter(a.split(" ")[0] for a in x)
    print(len(got), "people; makers, T1:", maker(out["t1"]), "new people:", maker(out["t1"][held]))
    both = (out["t1"] != "") & (out["flair"] != "")
    print("both headers known", both.sum(), "; same model in both", (out["t1"] == out["flair"])[both].sum())

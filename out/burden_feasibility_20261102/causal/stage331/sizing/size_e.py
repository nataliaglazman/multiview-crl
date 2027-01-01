"""How often are two equally good codes called different, in either direction, with the final rule? And how often is a true gap called?"""
import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "stage331")
import graph331 as G
from size331 import *
if __name__ == "__main__":
    t, worlds = time.time(), int(sys.argv[1])
    with Pool(11) as pool: got = pool.map(world, [(9000 + s, ["con|a", "con|b", "ae|a", "reg|a"], 400, 40, .8, 20, (.4, .2)) for s in range(worlds)], chunksize=1)
    rows = lambda w, c: np.array([w[f"{c}|{s}"]["brain-table"] for s in range(3)])
    for a, b in (("con|a", "con|b"), ("con|a", "ae|a"), ("reg|a", "con|a")):
        v = [G.versus(rows(w, a), rows(w, b)) for w in got]; words = [x["word"] for x in v]
        print(f"{a} - {b}: average gap {np.mean([x['gap'][0] for x in v]):+.3f}; better {words.count('better graph')}, worse {words.count('worse graph')}, no clear difference {words.count('no clear difference')} of {worlds}; interval holds the average gap in {np.mean([x['gap'][1] <= np.mean([y['gap'][0] for y in v]) <= x['gap'][2] for x in v]):.2f}")
    print(f"{time.time() - t:.0f} s")

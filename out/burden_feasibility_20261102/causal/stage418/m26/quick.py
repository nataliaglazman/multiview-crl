import sys, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
S=Path(__file__).resolve().parent; C,D=S.parents[1],S.parents[2]
sys.path[:0]=[str(C/f"stage{k}") for k in (277,413,398,302,296,414,326)]
import wide413 as W
if __name__=="__main__":
    names,own=W.truth(); jobs=[(k,v) for k in ("own2_6","other2_6") for v in range(2)]
    z={k:np.load(S/f"codes/{k}.npz")["test"] for k in ("own2_6","other2_6")}
    with ProcessPoolExecutor(4) as p:
        for (k,v),r in zip(jobs,p.map(W.read,[(z[k][v],own) for k,v in jobs])): print(k,("T1","FLAIR")[v]," ".join(f"{n} {x:.3f}" for n,x in zip(names,r)),flush=True)

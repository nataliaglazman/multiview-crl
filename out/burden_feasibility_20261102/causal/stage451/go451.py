"""Stage 451: stage 449's people through late_match.py. python go451.py gate | run    Prints group-level numbers only."""
import contextlib, io, sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parent / "stage449")]
import numpy as np, late_scan as L
assert Path(L.__file__).parent == H
import load449
assert load449.LS is L

def arrays():
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        d = load449.build(); ok = load449.check(d)
    assert ok, "stage 449's own checks"
    return d

if __name__ == "__main__":
    d = arrays(); A = [d[k] for k in ("F1", "F2", "Y1", "Y2")]
    if sys.argv[1] == "gate":
        k, y1, y2 = L.composite(*A[2:]); R = L.readings(*(x[k] for x in A[:2]), y1); s = L.study(L.chance(R["as it is"][0]), y1, y2, *R["as it is"])
        print(f"GATE: {k.sum()} people, true change {s[0]:.3f}, as it is kept {100*s[1]:.0f}%, left {100*s[2]:.0f}%")
        good = k.sum() == 1336 and f"{s[0]:.3f}" == "0.672" and round(100 * s[1]) == 60 and round(100 * s[2]) == -4
        print("GATE PASSES" if good else "GATE FAILS"); sys.exit(not good)
    import late_match as M
    M.run(*A, "everybody"); q = d["field"] == "3T"; assert q.sum() == 804
    M.run(*(x[q] for x in A), "3T only", verdict=False)

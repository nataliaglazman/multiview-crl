import json
import sys
from pathlib import Path

import numpy as np

import aside418 as S

A = Path(sys.argv[1])
O, f = A / "stage418s2", A / "stage418fine/bias"
at = lambda n: O / f"bias/{n}_0_side.npz"
check = {"16 regions": S.halved(O, A, [A / f"stage384/bias/Rc_{i}_side.npz" for i in range(3)]), "2 mm whole brain": S.halved(O, A, [at(f"c{s}") for s in S.SEEDS]), "1 mm whole brain": S.halved(O, A, [f / f"x{s}_0_side.npz" for s in S.SEEDS])}
print("CHECK", json.dumps(check))
if [v[0] for v in check.values()] != [52, 18, 21]:
    sys.exit("THE CORRECTED CHECK FAILS: no count")
every, out = S.arms(O), {}
for arm, runs in every.items():
    names = ["+".join(b) for b in runs]
    if not S.is_out(names[0]):
        out[arm] = S.halved(O, A, [at(n) for n in names])
for n in ("x42+h128N", "x1+h128N", "x2+h128N", "gN", "Rc0+gN"):
    out[f"1 mm: {n}"] = S.halved(O, A, [f / f"{n}_0_side.npz"])
for k, v in out.items():
    print(f"{k}: {v[0]}" + (f" ({', '.join(map(str, v[1:]))})" if len(v) > 1 else ""))
print("COUNT DONE")

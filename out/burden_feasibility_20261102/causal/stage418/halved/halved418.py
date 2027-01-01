"""How many of the 245 measures have their bias at least halved, plain and with site averages out, autoencoder + task, three copies (county/RULES_Y.md's count).   python halved418.py O --adni A"""
import json
import sys
from pathlib import Path

import numpy as np


def bias_one(O, name):
    import levels_real418 as J

    if not (O / f"bias/{name}_0_side.npz").exists():
        J.SETS[name] = [name]
        J.bias_one(O, name)


def main():
    import aside418 as S
    import layers409 as L
    import levels_real418 as J
    import read384 as Q
    import score418u as U
    from joblib import Parallel, delayed

    O, A = Path(sys.argv[1]), Path(sys.argv[3])
    p, ids, files = Q.people_of(O, "all"), np.load(A / "stage384/ids.npy").astype(str), U.found(A)
    site = S.info_of(A, ids)["site"]
    for n in ("r42", "r1", "r2"):
        if not (O / f"local/gram_{n}Y.npz").exists():
            code, who = Q.code_file(files[n])
            assert np.array_equal(np.concatenate(who), ids)
            J.save(O, f"{n}Y", [S.average_out(y, site, L.N) for y in code], p)
    Parallel(n_jobs=3)(delayed(bias_one)(O, f"{n}Y") for n in ("r42", "r1", "r2"))
    price = np.load(A / "stage384/bias/Rc_0_side.npz")["price"]
    far = max(float(np.abs(np.load(O / f"bias/{n}Y_0_side.npz")["price"] - price).max()) for n in ("r42", "r1", "r2"))
    T, out = A / "stage418three/bias", {}
    for k, name in (("c", "contrastive"), ("q", "contrastive + task"), ("e", "autoencoder"), ("r", "autoencoder + task")):
        out[f"{name}, as it is"] = S.halved(O, A, [T / f"{k}{s}_0_side.npz" for s in (42, 1, 2)])
        if k != "e":
            out[f"{name}, site averages out"] = S.halved(O, A, [O / f"bias/{k}{s}Y_0_side.npz" for s in (42, 1, 2)])
    old = {"contrastive, as it is": [18, 19, 17, 19], "contrastive + task, as it is": [47, 50, 49, 43], "contrastive, site averages out": [10, 12, 10, 11], "contrastive + task, site averages out": [32, 33, 29, 31]}
    if far > 1e-9 or any(out[k] != v for k, v in old.items()):
        raise SystemExit(f"A CHECK FAILS: {far}, {out}")
    out = {"counts (middle of three; each copy)": out}
    (O / "halved.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out) + "\nHALVED DONE", flush=True)


if __name__ == "__main__":
    import halved418

    halved418.main()

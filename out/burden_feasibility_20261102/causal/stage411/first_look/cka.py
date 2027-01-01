"""How alike are two sets of features? Debiased CKA (Song et al. 2012; Kornblith et al. 2019) from the saved products between people. Plain Python, read only; prints group numbers.
   python3 cka.py ADNI_FOLDER > cka.json      The 272 people no network was trained on; columns scaled as in the readings (first fold). 1: the same people look alike in both; 0: unrelated."""
import ast
import json
import struct
import sys
import zipfile
from array import array
from operator import mul
from math import sqrt


def head(f):
    b = f.read(10); n = struct.unpack("<H", b[8:10])[0]
    return ast.literal_eval(f.read(n).decode())


def held_of(A):
    with zipfile.ZipFile(f"{A}/stage384/local/people.npz") as z, z.open("held.npy") as f:
        h = head(f); assert h["descr"] == "|b1", h
        return [i for i, x in enumerate(f.read()) if x]


def products(path, view, on):
    """The first fold's products among these people, centred for the unbiased estimate; one flat list."""
    with zipfile.ZipFile(path) as z, z.open(f"all_{view}.npy") as f:
        h = head(f); assert h["descr"] == "<f8" and not h["fortran_order"], h
        n = h["shape"][-1]; k = []
        for i in range(n):
            row = array("d"); row.frombytes(f.read(8 * n))
            if i in keep:
                k.append([row[j] for j in on])
    return centre(k)


def centre(k):
    m = len(k)
    for i in range(m):
        k[i][i] = 0.0
    s = [sum(r) for r in k]; t = sum(s) / ((m - 1) * (m - 2))
    s = [x / (m - 2) for x in s]
    out = array("d", (0.0 if i == j else k[i][j] - s[i] - s[j] + t for i in range(m) for j in range(m)))
    size = sqrt(sum(map(mul, out, out)))
    return array("d", (x / size for x in out))


if __name__ == "__main__":
    A = sys.argv[1]; on = held_of(A); keep = set(on); S = (42, 1, 2, 3, 4, 5); assert len(on) == 272
    W, R4, R8, R3 = f"{A}/stage406/bias_run/local/gram_", f"{A}/stage400/local/gram_", f"{A}/stage408/local/gram_", f"{A}/stage384/local/gram_"
    F = {f"{x}_{k}{s}": f"{W}{x}_{k}{s}.npz" for x in ("p8", "code") for k in "ca" for s in S} | {f"p8_u{s}": f"{R8}start{s}.npz" for s in S}
    F |= {f"r8_{k}": f"{R4}p8{k}.npz" for k in ("c0", "c1", "c2", "a", "u0", "u1", "u2")} | {"rcode_c0": R3 + "Rc0.npz", "rcode_c1": R3 + "Rc1.npz", "rcode_c2": R3 + "Rc2.npz", "rcode_a": R3 + "Ra.npz", "simclr": R3 + "Sf.npz"}
    names = list(F); out = {"names": names, "people": len(on)}
    x = {(n, v): products(F[n], v, on) for n in names for v in (0, 1)}
    for v, w in enumerate(("T1", "FLAIR")):
        out[w] = [[round(sum(map(mul, x[a, v], x[b, v])), 5) for b in names] for a in names]
    out["T1 with FLAIR, same network"] = [round(sum(map(mul, x[a, 0], x[a, 1])), 5) for a in names]
    json.dump(out, sys.stdout)

"""Stage 457: are stage 427's three exports what the rules ask for? Standard Python only (runs on the login node); prints no person's ID or value.   python3 check457.py ADNI REFERENCE FILE FILE FILE"""
import ast
import hashlib
import json
import sys
import zipfile


def parts(path):
    z, out = zipfile.ZipFile(path), {}
    for m in z.namelist():
        b = z.read(m)
        size, at = (int.from_bytes(b[8:10], "little"), 10) if b[6] == 1 else (int.from_bytes(b[8:12], "little"), 12)
        head = ast.literal_eval(b[at : at + size].decode())
        out[m[:-4]] = (head["shape"], b[at + size :])
    return out


adni, reference, *files = sys.argv[1:]
want, wrong = parts(f"{adni}/{reference}"), []
for f in files:
    try:
        d = parts(f"{adni}/{f}")
        step = json.loads(d["meta"][1].decode("utf-32-le").rstrip("\0"))["step"]
        for s in ("train", "val", "test"):
            if hashlib.sha256(d[f"ids_{s}"][1]).digest() != hashlib.sha256(want[f"ids_{s}"][1]).digest():
                wrong.append(f"{f}: other people or another order in {s}")
            if d[f"code_{s}"][0] != (2, want[f"ids_{s}"][0][0], 512):
                wrong.append(f"{f}: code size {d[f'code_{s}'][0]} in {s}")
        if int(step) != 20000:
            wrong.append(f"{f}: step {step}")
    except Exception as e:
        wrong.append(f"{f}: {type(e).__name__}")
print("EXPORTS FIT" if not wrong else "EXPORTS DO NOT FIT: " + "; ".join(wrong))

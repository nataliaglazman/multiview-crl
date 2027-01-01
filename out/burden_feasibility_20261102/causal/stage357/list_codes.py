"""Run on the login node by ssh (standard library only), as stage 347's list_codes.py: checksum, width and step of the code files that stage did not name. Prints JSON; opens no per-person array."""
import ast, hashlib, json, struct, zipfile
def npy(f):
    f.read(6); v = f.read(2)[0]
    n = struct.unpack("<H" if v == 1 else "<I", f.read(2 if v == 1 else 4))[0]
    return ast.literal_eval(f.read(n).decode())
def info(p):
    with zipfile.ZipFile(p) as z:
        with z.open("code_train.npy") as f: shape = npy(f)["shape"]
        meta = {}
        if "meta.npy" in z.namelist():
            with z.open("meta.npy") as f:
                npy(f); meta = json.loads(f.read().decode("utf-32-le").rstrip("\0"))
        ids = all(f"ids_{s}.npy" in z.namelist() for s in ("train", "val", "test"))
    return {"file": p, "sha": hashlib.sha256(open(p, "rb").read()).hexdigest()[:12], "units": shape[2], "step": meta.get("step"), "ids": ids}
out = {}
for s in (42, 1, 2):
    for w in (8, 16, 32, 64, 128, 256, 512):
        out.setdefault(f"L{w}", {})[s] = info(f"stage{272 if w == 512 else 288}/exports_ckpt/adni_n4_96_codebatch_predict0_c{w}_20k_j3_aeenc_scanonly_s{s}_step20k.npz")
    for w in (32, 64, 128, 512, 1024):
        out.setdefault(f"O{w}", {})[s] = info(f"stage150/c{w}/exports/adni_n4_96_codebatch_predict1_c{w}_20k_j3_s{s}.npz")
    out.setdefault("E512", {})[s] = info(f"stage262/codes/E512_s{s}.npz")
print(json.dumps(out, indent=1))

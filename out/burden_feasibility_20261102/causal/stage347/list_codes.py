"""Run on the login node by ssh (standard library only): checksum, step and width of each of the 42 code files. Prints JSON; opens no per-person array."""
import ast, hashlib, json, struct, zipfile
STOP = {512: (8000, 16000, 8000), 256: (6000, 8000, 8000), 128: (12000, 18000, 12000), 64: (8000, 12000, 10000), 32: (8000, 8000, 18000), 16: (6000, 4000, 8000), 8: (8000, 14000, 6000)}
def npy(f):
    f.read(6); v = f.read(2)[0]
    n = struct.unpack("<H" if v == 1 else "<I", f.read(2 if v == 1 else 4))[0]
    return ast.literal_eval(f.read(n).decode())
out = {}
for w, stops in STOP.items():
    for i, s in enumerate((42, 1, 2)):
        c = f"stage{272 if w == 512 else 288}/exports_ckpt/adni_n4_96_codebatch_predict0_c{w}_20k_j3_aeenc_scanonly_s{s}_step{stops[i] // 1000}k.npz"
        a = f"{'stage175' if w in (512, 64) else 'stage288/ae'}/ae96_u{w}_s{s}/trained.npz"
        for kind, p in ((f"C{w}", c), (f"A{w}", a)):
            with zipfile.ZipFile(p) as z:
                with z.open("code_train.npy") as f:
                    shape = npy(f)["shape"]
                meta = {}
                if "meta.npy" in z.namelist():
                    with z.open("meta.npy") as f:
                        npy(f); meta = json.loads(f.read().decode("utf-32-le").rstrip("\0"))
            sha = hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
            out.setdefault(kind, {})[s] = {"file": p, "sha": sha, "units": shape[2], "step": meta.get("step"), "want_step": stops[i] if kind[0] == "C" else None}
print(json.dumps(out, indent=1))

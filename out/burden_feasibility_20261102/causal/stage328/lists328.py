"""Stage 328: makes the two lists the job reads. codes328.json: each saved code's file, step, units and checksum (taken on the cluster). sets328.json: stage 314's groups
of measures and its reads of the 512-unit contrastive code's particular parts (gate). File and measure names only.   python lists328.py   (on the PC, in causal/stage328)"""
import json, subprocess
from pathlib import Path

H, SEEDS = Path(__file__).resolve().parent, (42, 1, 2)
RUN = "adni_n4_192_codebatch_predict0_c{}_20k_j3_{}5_scanonly_s{}_step{}.npz"
C = {512: (16000, 10000, 12000), 256: (12000, 10000, 20000), 128: (14000, 18000, 16000), 64: (12000, 18000, 20000)}  # where the contrastive runs stopped (seeds 42, 1, 2)
A = {512: (4000, 2000, 4000), 256: (6000, 4000, 4000), 128: (6000, 6000, 6000), 64: (6000, 4000, 6000)}  # the autoencoders' own stops
files = {}
for u in C:
    home = "stage313" if u == 512 else "stage315"
    for i, s in enumerate(SEEDS):
        con = f"stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step{C[u][i] // 1000}k.npz" if u == 512 else "stage313/exports/" + RUN.format(u, "aeenc", s, C[u][i])
        for kind, f, step in ((f"R{'1' if u == 512 else u}", con, C[u][i]), (f"P{'1' if u == 512 else u}", f"{home}/exports/" + RUN.format(u, "aerecon", s, A[u][i]), A[u][i]),
                              (f"P{'1' if u == 512 else u}t", f"{home}/exports/" + RUN.format(u, "aerecon", s, C[u][i]), C[u][i])):
            files.setdefault(kind, {})[str(s)] = {"file": f, "step": step, "units": u}
for s, k in zip(SEEDS, (8, 16, 8)):
    files.setdefault("Rstop", {})[str(s)] = {"file": f"stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{s}_step{k}k.npz", "step": 1000 * k, "units": 512}
names = [v["file"] for k in files.values() for v in k.values()]
got = subprocess.run(["ssh", "-o", "BatchMode=yes", "aicheadnode", "cd /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni && sha256sum " + " ".join(sorted(set(names)))], capture_output=True, text=True, check=True).stdout
sha = {f: h[:12] for h, f in (line.split() for line in got.splitlines())}
for k in files.values():
    for v in k.values():
        v["sha"] = sha[v["file"]]
stops = subprocess.run(["ssh", "-o", "BatchMode=yes", "aicheadnode", "cd /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni && tail -n +1 stage313/stops/*.txt stage315/stops/*.txt"], capture_output=True, text=True, check=True).stdout
said = {b.split(".txt <==")[0].split("/")[-1]: [int(x) for x in b.split("<==")[1].split()] for b in stops.split("==> ")[1:]}
for u in C:
    for i, s in enumerate(SEEDS):
        assert said[f"P{'1' if u == 512 else u}_s{s}"] == [A[u][i], C[u][i]] and (u == 512 or said[f"R{u}_s{s}"] == [C[u][i]]), (u, s)
(H / "codes328.json").write_text(json.dumps(files, indent=1))
d = json.loads((H.parent / "stage314/out/result.json").read_text())
types = [t for t in d["sets"] if t[0].isupper() and t != "Vessels, optic chiasm"]
own = {how: {"middle": d["cells"]["R1"][w]["own parts, faint third"][0]} for how, w in (("T1", "T1"), ("FLAIR", "FLAIR"), ("side", "side"), ("average", "code"))}
out = {**{k: d["sets"][k] for k in ("average", "faint third", "middle third", "strong third")}, "types": {t: [x for x in d["sets"][t] if x in set(d["sets"]["average"])] for t in types}, "stage 314, R1's particular parts, faint third": {h: v["middle"] for h, v in own.items()}}
assert sorted(x for v in out["types"].values() for x in v) == sorted(out["average"]) and sorted(sum((out[f"{t} third"] for t in ("faint", "middle", "strong")), [])) == sorted(out["average"])
(H / "sets328.json").write_text(json.dumps(out, indent=1))
print(len(set(names)), "files;", {k: len(v) for k, v in out["types"].items()}, out["stage 314, R1's particular parts, faint third"])

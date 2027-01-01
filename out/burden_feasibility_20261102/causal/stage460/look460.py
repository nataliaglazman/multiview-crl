"""Stage 460, on the login node, standard Python only: are the 27 networks, their reports and saved codes there, and what were they trained on? Settings and counts only, no person. usage: python3 look460.py ADNI"""
import collections
import json
import os
import sys

A, seen, missing = sys.argv[1], collections.defaultdict(collections.Counter), []
ONE, TWO = "adni_n4_192_codebatch_predict0_{}c512_20k_j3_{}5_scanonly_s{}", "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_{}_scanonly_s{}"
KINDS = {"b": (ONE, "own256share_", "aerecon", 20000, "stage427/exports/{}_step20000.npz"), "o": (TWO, "own256w4_", "aeenc", 20000, "stage420/exports/{}_step20000.npz"),
         "e": (TWO, "own256share_", "aerecon", 20000, "stage420/exports/{}_step20000.npz"), "s": (TWO, "small256w4_", "aeenc", 20000, "stage415/exports/{}_step20000.npz"),
         "p": (TWO, "", "aeenc", 20000, "stage333/exports/{}_step20000.npz"), "q": (TWO, "", "aerecon", 20000, "stage344/exports/{}_step20000.npz"),
         "t": ("adni_n4_96_s404_codebatch_b64_predict0_c512_20k_j1p5_aeenc_scanonly_s{2}", "", "", 20000, "stage404/exports/{}_step20000.npz"),
         "u": ("adni_n4_96_uniform_lr3e4_predict0_c512_40k_j1p5_aerecon_scanonly_s{2}", "", "", 40000, "stage353/exports/{}_step40000.npz")}
for k, (name, small, loss, step, code) in KINDS.items():
    for s in (42, 1, 2):
        run = name.format(small, loss, s)
        runs = "stage404/runs" if k == "t" else "runs"
        for f in (f"{runs}/{run}/model_{step:05d}.pt", f"{runs}/{run}/report.json", code.format(run)):
            if not os.path.exists(f"{A}/{f}"):
                missing.append(f)
        a = json.load(open(f"{A}/{runs}/{run}/report.json"))["args"]
        for x in ("bank", "extra_bank", "steps", "cut_residual", "real", "recon_only", "recon_weight", "backbone", "jitter", "keep_checkpoints", "init_run", "tau", "lr", "shared_encoder", "content_units"):
            seen[k][x, str(a.get(x, "-")).split("/")[-1][:30]] += 1
        seen[k]["seed right", str(a["seed"]) == str(s), type(a["seed"]).__name__] += 1
        keys = sorted(a)
for k, x in seen.items():
    print(k, dict(x))
print("missing", missing), print(keys)

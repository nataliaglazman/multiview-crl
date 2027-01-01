"""Stage 425, on the login node, standard Python only: are all 57 networks, their reports and saved codes there, and what were they trained on? Prints settings and counts, no person. usage: python3 look425.py ADNI"""
import collections
import glob
import json
import os
import sys

A, seen, missing = sys.argv[1], collections.Counter(), []
R = "adni_n4_192_codebatch_predict0_{}c512_20k_j3_{}5_scanonly_s{}"
for s in (42, 1, 2):
    todo = [(R.format("small256w4_", "aeenc", s), 20000, "stage421/exports/{}_step20000.npz"), (R.format("", "aeenc", s), 20000, "stage276/exports/{}_step20k.npz"), (R.format("", "aerecon", s), 20000, "stage344/exports/{}_step20000.npz")]
    joined = json.load(open(f"{A}/stage330/joined.json"))[f"F16_s{s}"]["stops"]
    for i in range(16):
        k = json.load(open(f"{A}/stage330/curves/F16_g{i:02d}_s{s}.json"))["stop"]
        assert joined[f"g{i:02d}"] == k
        todo.append((f"adni_n4_192_F16_g{i:02d}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}", k, f"stage330/joined/F16_s{s}.npz"))
    for run, k, code in todo:
        for f in (f"runs/{run}/model_{k:05d}.pt", f"runs/{run}/report.json", code.format(run)):
            if not os.path.exists(f"{A}/{f}"):
                missing.append(f)
        r = json.load(open(f"{A}/runs/{run}/report.json"))
        a = r["args"]
        seen[a["bank"].split("/")[-1], a.get("extra_bank", "no such option"), a["seed"] == str(s), a["cut_residual"], a["real"] if "real" in a else "-"] += 1
        last = r
print(dict(seen)), print("missing", missing), print(sorted(last)), print({k: v for k, v in last.items() if not isinstance(v, (dict, list)) and k != "ids"})
print(sorted(last["args"]))

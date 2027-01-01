"""Stage 465, on the login node, standard Python only, reads only: the report settings that E1 compares, for the twelve trained networks, as JSON. Settings only, never a name.   cat netlist.py look465.py | python3 - ADNI"""
import json
import os
import sys

out = {}
for n, w in NET.items():
    d = f"{sys.argv[1]}/{w['runs']}/{w['run']}"
    a = json.load(open(f"{d}/report.json"))["args"]
    out[n] = {k: a[k] for k in ("bank", "extra_bank", "seed", "steps", "recon_only", "small_matches") if k in a}
    out[n]["bank"] = out[n]["bank"][out[n]["bank"].rfind("/adni/"):]
    assert os.path.exists(f"{d}/model_{w['step']:05d}.pt"), n
print(json.dumps(out, indent=0))

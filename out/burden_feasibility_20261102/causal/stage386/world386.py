"""Made-up codes for the rehearsal, beside stage 322's made-up cluster folder. No real data.
   python world386.py codes ADNI      F16 and Ap from the folder's made-up region codes: Ap is the noisier
   python world386.py saved ADNI OUT.json      stage 371's averages of these codes, by stage 304's own reading (another path than combine386's gate)"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

adni = Path(sys.argv[2])
if sys.argv[1] == "codes":
    for i, (out, src, loud) in enumerate((("stage330/joined/F16_s42", 42, .5), ("stage330/joined/F16_s1", 1, .5), ("stage330/joined/F16_s2", 2, .5), ("stage352/joined/Ap_s42", 42, 1.5))):
        r = np.random.default_rng([386, i])
        with np.load(adni / f"stage305/joined/R512_s{src}.npz") as d:
            x = {k: d[k] for k in d.files}
        x = {k: (v + loud * r.standard_normal(v.shape)).astype(np.float32) if k.startswith("code") else v for k, v in x.items()}
        (adni / out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(adni / f"{out}.npz", **x)
else:
    import adni_anchors as A
    import both304 as B
    import combine386 as X

    a = Namespace(adni=str(adni), anchors=str(adni / "stage105/anchors.csv"), freesurfer=str(adni / "stage138/freesurfer.csv"), manifest=str(adni / "bank_n4_64/manifest.csv"))
    reps, ids = A.representations({f"{k}_{s}": str(adni / f) for (k, s), (f, _) in X.FILES.items()}, {}, [], None)
    names, rows, y, cov, seed = B.table("whole", ids, a)
    at = [list(names).index(m["name"]) for m in X.LIST]
    r = {h: B.read(reps, rows, len(ids[0]), y, cov, seed, h, list(reps))[0][:, at] for h in B.HOW}
    out = {}
    for kind, runs in (("F16", [0, 1, 2]), ("Ap", [3])):
        for scans, v in (("one scan", (r["T1"] + r["FLAIR"]) / 2), ("both scans", r["both"])):
            for g, e in X.kinds(v).items():
                out[f"{kind}; {scans}; {g}"] = e[runs].tolist()
    Path(sys.argv[3]).write_text(json.dumps(out))
    print("PEOPLE", int((rows < len(ids[0])).sum()), int((rows >= len(ids[0])).sum()))

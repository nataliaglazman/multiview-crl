"""Stage 330's saved reads of the 1 mm code of 16 regions (F16) in the shape of stage 313's parts (names, r2, boot), group results only.
R1 was read by both stages, so it shows whether the two readings, and their resamples of people, are the same. Usage: regional_parts.py <folder of stage 330's pickles>"""
import json, pickle, sys
from pathlib import Path
import numpy as np

H, src = Path(__file__).resolve().parent, Path(sys.argv[1])
names = json.loads((H.parent / "causal/stage330/score_r2.json").read_text())["names"]; m = len(names)
for code in ("R1", "F16"):
    got = [pickle.loads((src / f"{code}_s{s}.pkl").read_bytes())["result"] for s in (42, 1, 2)]
    if code == "R1": print("holds", {k: (list(v) if isinstance(v, dict) else v) for k, v in got[0].items()}, {k: np.shape(v) for k, v in got[0]["boot"].items()})
    for v in ("T1", "FLAIR"):
        r2 = np.stack([g["r2h"][v]["kernel"][:m] for g in got]); boot = np.stack([np.asarray(g["boot"][v])[:, :m] for g in got])
        if code == "R1":
            with np.load(H / f"data/read_R1_{v}.npz") as d:
                k = [names.index(x) for x in d["names"]]
                best = [int(np.argmin([abs(row - q[k]).max() for q in r2])) for row in d["r2"]]
                print(v, "R1 in stages 330 and 313: runs match", best, "largest gap", abs(d["r2"] - r2[best][:, k]).max(), "resamples", abs(d["boot"] - boot[best][:, :, k]).max())
        np.savez(H / f"data/read_{'R1in330' if code == 'R1' else code}_{v}.npz", names=np.array(names), r2=r2, boot=boot.astype(np.float32))
        print(v, code, r2.shape, boot.shape)

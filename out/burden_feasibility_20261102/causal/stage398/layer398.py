"""Stage 398, ADDENDUM.md point 7 (described only): the layer before the code, read by stage 384's functions (layer384_copy.py, unchanged).   layer398.py      -> layer.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
source = (S / "layer384_copy.py").read_text().split("\nout = {}\n")[0].replace('DEV, ALPHA, GAMMA = "cuda"', 'DEV, ALPHA, GAMMA = "cpu"')
exec(compile(source, "layer384_copy.py", "exec"), globals())
NAME = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_nb1999_codebatch_predict0_c11_20k_s{}"
RUNS = Path("out/burden_feasibility_20261102/runs")   # from the repository root
JOBS = [("old", s) for s in (6, 7)] + [("new", s) for s in range(6, 11)]

if __name__ == "__main__":
    t0, out = time.time(), {}
    past = json.loads((S / "layer384_old.json").read_text())["whole, 11 units, random, s302a"]
    for kind, seed in JOBS:
        name = NAME.format("_quiet398" if kind == "new" else "", seed)
        b = np.load(S / f"bundles/new_{seed}.npz" if kind == "new" else D / f"causal/stage302/bundles/{name}.npz", allow_pickle=True)
        names, own = json.loads(str(b["meta"]))["content_factor_names"], b["z_own"]
        for state in ("trained", "untrained"):
            code, maps, last = inputs(str(RUNS / name), state == "trained")
            for i in range(2):
                w = last[i].weight.detach().numpy(), last[i].bias.detach().numpy()
                assert np.abs(maps[i] @ w[0].T + w[1] - code[i]).max() < 1e-3 * max(1, np.abs(code[i]).max()), "the caught layer does not give the code"
            if state == "trained":
                gap = max(np.abs(code[i] - b[f"emb_view{i + 1}"]).max() / b[f"emb_view{i + 1}"].std() for i in range(2))
                assert gap < 1e-2, f"code differs from the saved one by {gap}"
            scale = lambda x: x / np.sqrt((x**2).sum(1).mean())
            for what, (p, q) in {"code": [z(c) for c in code], "map": [z(m) for m in maps]}.items():
                r = {"T1": read(p, own), "FLAIR": read(q, own), "both": read(np.hstack([scale(p), scale(q)]), own)}
                out[f"{kind}|{seed}|{state}|{what}"] = {k: v.tolist() for k, v in r.items()}
                line = f"{time.time() - t0:5.0f} s {kind} {seed} {state:9s} {what:4s}"
                if kind == "old":
                    was = past["reads"][past["seeds"].index(seed)][f"{state}; {what}"]
                    line += f" largest distance to stage 384's {max(np.abs(np.array(was[k]) - r[k]).max() for k in r):.1e};"
                print(line, "; ".join(f"{k} " + " ".join(f"{n} {v:.2f}" for n, v in zip(names, x)) for k, x in r.items()), flush=True)
                (S / "layer.json").write_text(json.dumps({"names": names, "reads": out}, indent=1) + "\n")
    print("LAYER DONE")

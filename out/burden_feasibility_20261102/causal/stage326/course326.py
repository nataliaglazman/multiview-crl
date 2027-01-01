"""Stage 326, described only: every factor's own part over training, from the networks a run kept every 2,000 steps (stage 326's
reader; lower of T1 and FLAIR). Used on 23 Dec to ask whether 20,000 steps are enough; no rule reads it.

    python causal/stage326/course326.py OUT.json STEP,STEP,... RUN [RUN ...]     (from the repository root; adds to OUT.json)

A run is given by its name in runs/ or in this stage's folder on /data (the pilot's networks lie there until a run is done)."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "stage267"), str(HERE), str(HERE.parent / "stage302"), str(D)]
SLOW = Path("/data/natalia/synthetic_banks/stage326/runs")


def main(out, steps, names):
    import torch
    import warm  # before the others, which put their own folders first on the path

    assert warm.__file__.endswith("stage267/warm.py")
    import read326 as K
    import score326 as Q

    assert names and all(names), "no run was named"
    out, start = Path(out), time.time()
    done = json.loads(out.read_text()) if out.exists() else {}
    for name in names:
        run = next(p for p in (D / "runs" / name, SLOW / name) if p.exists())
        todo = [s for s in steps if f"{name} {s}" not in done and (run / f"model_{s:05d}.pt").exists()]
        if not todo:
            continue
        report, model, pool, residual, _ = warm.load_ae_run(run, "cuda", trained=True)
        a = report["args"]
        factors, own, _ = Q.people(D.parents[1] / a["bank"], eight="_s302a" in a["bank"] or "_s326" in a["bank"])
        test = warm.Bank(a["bank"], "test", a["t1key"], 1000, residual)
        for s in todo:
            state = torch.load(run / f"model_{s:05d}.pt", map_location="cpu", weights_only=False)
            assert int(state["step"]) == s
            model.load_state_dict(state["model"])
            pool.load_state_dict(state["pool"])
            code = warm.features(model.eval(), test, "cuda", pool=pool.eval())["code"]
            reads = [K.read_gpu(c.astype(np.float64), own, [c.shape[1]]) for c in code]
            done[f"{name} {s}"] = {f: [float(r[i]) for r in reads] for i, f in enumerate(factors)}
        part = out.with_suffix(".part")
        part.write_text(json.dumps(done))
        os.replace(part, out)
        print(f"{name}: steps {todo} at {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3:])

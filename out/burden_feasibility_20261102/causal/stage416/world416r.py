"""Stage 416's rehearsal of the reading job on made-up people, in a copy of stage 384's rehearsal folder (world384r.py's people), with a built-in answer.
   python world416r.py make ADNI WORLD           runs in that checkout, with the job's PYTHONPATH
   python world416r.py driver SCRIPT ARGS        SCRIPT with the made-up table
WORLD better: L's codes hold more signals from step 30,000 on, X's hold P20's; P and L know their training people by heart, X does not. Right words: 1 LONGER HELPS, 2 and 3 no gain, 4 LESS MEMORISING, PILOT PASSES.
WORLD level: no code holds more than P20's and all know their people by heart. Right words: no HELPS, not less memorising, PILOT DOES NOT PASS."""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni, world):
    import read416 as R
    import score305 as S

    adni = Path(adni)
    train = Z.SPLIT["train"]
    n = {a: b.stop - b.start for a, b in Z.SPLIT.items()}
    everyone = np.hstack([Z.Z, Z.E])
    maps = {g: np.random.default_rng([416, i]).standard_normal((8, 32)) for i, g in enumerate(R.REGIONS)}
    F = lambda g, seen: seen[:, [(5 * R.REGIONS.index(g) + j) % seen.shape[1] for j in range(8)]] @ maps[g] / 8**0.5

    def code(g, more, heart, seed):
        r = np.random.default_rng([416, seed, R.REGIONS.index(g)])
        x = np.stack([F(g, everyone if more else everyone[:, :10]) + .5 * r.standard_normal((Z.N, 32)) for _ in range(2)])
        by_heart = np.zeros((Z.N, 32))  # the same in both scans, for training people only; everybody else gets as much noise, another in each scan
        by_heart[train] = r.standard_normal((Z.N, 32))[train]
        other = r.standard_normal((2, Z.N, 32))
        if heart:
            other[:, train] = by_heart[train]
        return x + 1.2 * other

    def save(where, g, step, x):
        path = adni / where.format(g=g)
        path.parent.mkdir(parents=True, exist_ok=True)
        S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"step": step})

    steps = {**{k: R.F16_END for k in R.P}, **{k: s for d in R.KEPT.values() for k, s in d.items()}}
    for i, k in enumerate(R.WHERE):
        for g in R.REGIONS:
            save(R.WHERE[k], g, steps[k], code(g, world == "better" and k[0] == "L", world == "level" or k[0] != "X", i))
    (adni / "stage416/logs").mkdir(parents=True, exist_ok=True)
    settings = {"bank": "bank", "init": "cold", "every": "2000", "seed": "42", "jitter": "3.0", "imix": "False", "init_run": "None"}

    def history(end, first=6., top=.2, imix=False):
        rows = []
        for s in range(0, end + 1, R.EVERY):
            t = s / end
            held = {"top1": {"mean": top + (.95 - top) * t}, "train_top1": {"mean": top + (.99 - top) * t}, "heldout_loss": 2 - 1.8 * t, "effective_rank": {"t1": 10. + t, "flair": 11. + t}}
            rows.append({"step": s, "loss": {} if s == 0 else {**({"imix": 3.} if imix else {}), "global": first * (1 - .99 * t)}, "heldout": held})
        return rows

    def run(folder, name, end, own, rows, lines):
        out = folder / "runs" / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps({"args": {**settings, "steps": str(end), "out": f"runs/{name}", **own}, "history": rows}))
        (folder / f"logs/{name}.log").write_text("\n".join([*lines, "DONE"]) + "\n")

    for g in R.REGIONS:
        (adni / "logs").mkdir(exist_ok=True)
        old = R.OLD.format(g=g, s=42)
        base = history(20000)
        run(adni, old, 20000, {}, base, [])
        net = adni / "runs" / old / "model_20000.pt"
        long = history(30000, .1)
        long[0]["heldout"] = base[-1]["heldout"]
        run(adni / "stage416", R.RUN["L"].format(g=g), 30000, {"init_run": str(net)}, long, [f"started from {net} saved at step 20000 (stage 416)", "step    50 global 0.150 0.64s/step"])
        run(adni / "stage416", R.RUN["X"].format(g=g), 50000, {"imix": "True"}, history(50000, imix=True), ["i-Mix: one view mixed each step", "step    50 imix 7.633 global 6.499 0.88s/step"])
    (adni / "stage416/curves").mkdir(exist_ok=True)
    (adni / "stage416/curves/none.json").write_text("{}")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")

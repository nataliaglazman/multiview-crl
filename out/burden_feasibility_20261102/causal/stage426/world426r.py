"""Stage 426's rehearsal of the reading job on made-up people, in a copy of stage 416's rehearsal folder (world384r.py's people), with a built-in answer. From stage 416's world416r.py.
   python world426r.py make ADNI WORLD           runs in that checkout, with the job's PYTHONPATH
   python world426r.py driver SCRIPT ARGS        SCRIPT with the made-up table
WORLD better: S's codes hold more signals, T's hold P20's. Right words: S HELPS, T no gain worth having (or can't tell), PILOT PASSES.
WORLD level: neither holds more. Right words: no HELPS, PILOT DOES NOT PASS."""
import json
import runpy
import sys
from pathlib import Path

import both304 as B
import numpy as np
import world384r as Z


def make(adni, world):
    import read384 as Q
    import read426 as R
    import score305 as S

    adni = Path(adni)
    train = Z.SPLIT["train"]
    everyone = np.hstack([Z.Z, Z.E])
    maps = {g: np.random.default_rng([416, i]).standard_normal((8, 32)) for i, g in enumerate(R.REGIONS)}

    def code(g, more, seed):
        r = np.random.default_rng([416, seed, R.REGIONS.index(g)])
        seen = everyone if more else everyone[:, :10]
        seen = seen[:, [(5 * R.REGIONS.index(g) + j) % seen.shape[1] for j in range(8)]] @ maps[g] / 8**0.5
        x = np.stack([seen + .5 * r.standard_normal((Z.N, 32)) for _ in range(2)])
        by_heart, other = r.standard_normal((Z.N, 32)), r.standard_normal((2, Z.N, 32))
        other[:, train] = by_heart[train]  # the same in both scans, for training people only
        return x + 1.2 * other

    for i, k in enumerate(R.WHERE):
        for g in R.REGIONS:
            path = adni / R.WHERE[k].format(g=g)
            path.parent.mkdir(parents=True, exist_ok=True)
            x = code(g, world == "better" and k == "S20", i)
            S.save(path.parent, path.stem, {a: x[:, b] for a, b in Z.SPLIT.items()}, {a: Z.IDS[b] for a, b in Z.SPLIT.items()}, {"step": R.STEPS})
    with np.load(adni / "stage384/local/people.npz") as d:
        y = d["y"]
    o = adni / "stage418q/local"
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "own.npz", own=y - y.mean(1, keepdims=True), size=y[:, :10], structures=np.array([f"s{i}" for i in range(10)]))
    if not (adni / "stage384/bias/Rc_0_side.npz").exists():
        (adni / "stage384/bias").mkdir(exist_ok=True)
        if not (adni / "stage384/local/gram_Rc0.npz").exists():
            Q.gram(adni / "stage384", adni, "Rc0")
        Q.ARMS["Rc"] = [["Rc0"]]
        Q.bias_part(adni / "stage384", "Rc", 0, "side")

    settings = {"bank": "bank", "init": "cold", "steps": "20000", "every": "2000", "seed": "42", "jitter": "3.0"}

    def history(added=None):
        rows = []
        for s in range(0, R.STEPS + 1, R.EVERY):
            t = s / R.STEPS
            held = {"top1": {"mean": .2 + .7 * t}, "train_top1": {"mean": .2 + .79 * t}, "heldout_loss": 2 - 1.8 * t, "effective_rank": {"t1": 10. + t, "flair": 11. + t}}
            rows.append({"step": s, "loss": {} if s == 0 else {"global": 6 * (1 - .99 * t), **({"small": 2 - t} if added else {})}, "heldout": held, **({"small": added(t)} if added else {})})
        return rows

    def run(folder, name, own, rows, lines):
        out = folder / "runs" / name
        out.mkdir(parents=True, exist_ok=True)
        (folder / "logs").mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps({"args": {**settings, "out": f"runs/{name}", **own}, "history": rows}))
        (folder / f"logs/{name}.log").write_text("\n".join([*lines, "DONE"]) + "\n")

    first = "step    50 global 5.499 small 1.9 0.64s/step"
    for g in R.REGIONS:
        run(adni, R.OLD.format(g=g, s=42), {}, history(), [])
        run(adni / "stage426", R.RUN["S"].format(g=g), {"small_matches": f"{g}: 16 own boxes, own scan, second look, weight 4.0", "resume_every": "500"},
            history(lambda t: {"weight now": 4., **{w: {"loss": 2 - t, "right": .1 + .5 * t, "right T1": .1, "right FLAIR": .1, "boxes above twice chance": 9} for w in ("train", "val")}}), ["small matches: 16 boxes, own scan, second look, weight 4.0", first])
        run(adni / "stage426", R.RUN["T"].format(g=g), {"small_matches": f"{g}: fine detail as shown, patterns 0123456789ab, weight 4.0", "resume_every": "500"},
            history(lambda t: {w: {"error T1": 1 - t / 2, "error FLAIR": 1 - t / 3, "saying nothing T1": 1., "saying nothing FLAIR": 1.} for w in ("train", "val")}), ["fine-detail task: [16, 14] patterns, weight 4.0", first])
    (adni / "stage426/curves").mkdir(exist_ok=True)
    (adni / "stage426/curves/none.json").write_text("{}")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(*sys.argv[2:4])
    else:
        B.table, sys.argv = Z.table, sys.argv[2:]
        runpy.run_path(sys.argv[0], run_name="__main__")

"""Stage 313's trainer copy against stage 276's (gate C; rules in causal/stage313/NOTES.md), on the CPU, on made-up scans.

  off      both repairs unused: R1's flags, and R1's flags with --recon-only, leave the same weights to the last bit
  in turn  --one-scan-type-at-a-time leaves the same networks, decoders and log as training both together
  resume   a P1 run stopped at step 4 and continued to 6 equals the run that never stopped, decoders included; stage
           276's copy, stopped the same way, does not (the fault being repaired)

  python causal/stage313/check_copy313.py WORKDIR        (from the repo root; the seven runs go four at a time)
"""
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT, D = HERE.parents[3], HERE.parents[1]
SOURCE = D / "bank_causal_nofield_fixedpos"
COPY = {"276": HERE.parent / "stage276", "313": HERE}
LINES = []


def say(line):
    print(line, flush=True)
    LINES.append(line)


def bank(out):
    """The first 64 training and 32 validation made-up people, every second voxel (32^3), under the 1 mm bank's names."""
    out.mkdir(parents=True)
    for split, src, n in (("train", "train", 64), ("val", "val", 32), ("test", "val", 32)):
        for key, name in (("t1_04", "t1"), ("flair", "flair")):
            x = np.load(SOURCE / f"{src}_{key}.npy", mmap_mode="r")[:n]
            np.save(out / f"{split}_{name}.npy", np.ascontiguousarray(x[..., ::2, ::2, ::2]))
        np.save(out / f"{split}_ids.npy", np.asarray([f"standin{split}{i:03d}" for i in range(n)]))


def flags():
    job = (HERE / "job_rebuild.sh").read_text()
    f = re.search(r"^FLAGS=\((.*?)\)$", job, flags=re.M | re.S)[1].replace('"$SEED"', "42").split()
    f[f.index("--code-batches") + 1] = "2"  # so that step 4 is a step at which a run may continue
    return f


def train(copy, work, name, how, steps):
    out = work / name
    env = dict(os.environ, PYTHONPATH=":".join(map(str, (COPY[copy], D, ROOT / "out/regional_pilot_20261028/shim", ROOT))),
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONWARNINGS="ignore", CUDA_VISIBLE_DEVICES="",
               PYTHONDONTWRITEBYTECODE="1")
    for last in steps:
        with open(out.with_suffix(".log"), "a") as log:
            subprocess.run([sys.executable, str(COPY[copy] / "warm.py"), str(work / "bank"), str(out), "cold", str(last), "2",
                            *how, "--device", "cpu"], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    text = out.with_suffix(".log").read_text()
    if not text.rstrip().endswith("DONE"):
        raise SystemExit(f"{name} failed:\n{text[-1500:]}")
    return text


def gap(a, b, step):
    """Largest difference between two runs' checkpoints: networks and, if both have them, decoders."""
    x, y = (torch.load(r / f"model_{step:05d}.pt", map_location="cpu") for r in (a, b))
    worst = 0.0
    for part in [("model",), ("pool",)] + ([("recon", "decoders")] if "recon" in x or "recon" in y else []):
        p, q = x, y
        for k in part:
            p, q = p[k], q[k]
        assert set(p) == set(q), part
        worst = max([worst] + [float((p[k].double() - q[k].double()).abs().max()) for k in p if p[k].numel()])
    return worst


def losses(run):
    rows = json.loads((run / "report.json").read_text())["history"]
    return [v for r in rows for v in (r["heldout"]["heldout_loss"], r.get("heldout_recon"), *r["loss"].values()) if v is not None]


def main():
    work = Path(sys.argv[1])
    if work.exists():
        shutil.rmtree(work)
    bank(work / "bank")
    p1 = flags()
    turn = "--one-scan-type-at-a-time"
    assert p1.count(turn) == 1 and p1.count("--recon-only") == 1
    both = [f for f in p1 if f != turn]
    r1 = [f for f in both if f != "--recon-only"]
    runs = {"c276": ("276", r1, [6]), "c313": ("313", r1, [6]), "p276": ("276", both, [6]), "p313": ("313", both, [6]),
            "t313": ("313", p1, [6]), "t313_stopped": ("313", p1, [4, 6]), "p276_stopped": ("276", both, [4, 6])}
    with ThreadPoolExecutor(4) as pool:
        text = dict(zip(runs, pool.map(lambda k: train(runs[k][0], work, k, runs[k][1], runs[k][2]), runs)))
    g = lambda a, b: [gap(work / a, work / b, s) for s in (2, 4, 6)]
    same = lambda a, b: max(abs(p - q) for p, q in zip(losses(work / a), losses(work / b)))
    ok = {}
    for name, a, b in (("off, R1's flags", "c276", "c313"), ("off, --recon-only", "p276", "p313"), ("in turn", "p313", "t313"),
                       ("resume", "t313", "t313_stopped")):
        ok[name] = max(g(a, b)) == 0 and same(a, b) == 0
        say(f"{name}: {b} against {a}, largest difference in any weight at steps 2, 4, 6: {g(a, b)}; in any logged loss:"
            f" {same(a, b)} -> {ok[name]}")
    ok["lines"] = "resumed the decoders too" in text["t313_stopped"] and "one scan type at a time" in text["t313"]
    broken = g("p276", "p276_stopped")
    ok["the fault"] = broken[1] == 0 and broken[2] > 1e-4
    say(f"stage 276's copy stopped at step 4 and continued, against never stopped: {broken} (the fault, shown)")
    r = json.loads((work / "t313" / "report.json").read_text())["history"]
    say(f"P1's held-out rebuilding loss at steps 0, 2, 4, 6: {[round(x['heldout_recon'], 4) for x in r]}")
    say("CHECK COPY 313 " + ("PASSES" if all(ok.values()) else f"FAILS {[k for k, v in ok.items() if not v]}"))
    (HERE / "check_copy313.txt").write_text("\n".join(LINES) + "\n")
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

"""Stage 450 (rules: causal/stage450/RULES.md): gates G2 and G3, inside the training job. After stage 438's check438.py. Prints and writes group numbers and counts only.

  python check450.py run REPORT LOG T_REPORT SEED STEPS EVERY OUT.json     G2: the run against stage 404's final run (T) of the same seed
  python check450.py people EXPORT.npz BANK                                G3: the code's people are the scans', none of the new ones trained on
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

T_IS = {"batch_size": "64", "code_neighbours": "63", "recon_only": "False", "lr": "None", "tau": "None", "projector": "None"}
HEAD = {"projector": "512", "match_head": "128"}
LINE = "throwaway matching head 512 -> 512 -> 128, shared by both views, random start (stage 450)"
TRAIN, NEW, HALF, START = 1121, 431, .5, .01


def run(report, log, partner, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, ref = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], ref["args"]
    off = {k: b.get(k) for k, v in T_IS.items() if str(b.get(k)) != v}
    if off or (b["steps"], b["every"], b["seed"]) != (str(steps), str(every), seed):
        sys.exit(f"G2: T's run is not the rules' one: {off}, {b['steps']} steps, seed {b['seed']}")
    want = {**b, **HEAD, "out": a["out"]}
    wrong = {k: (a.get(k), want.get(k)) for k in sorted(set(a) | set(want)) if str(a.get(k)) != str(want.get(k))}
    if wrong:
        sys.exit(f"G2: the run differs from T in more than the head: {wrong}")
    rows = mine["history"]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(r["heldout"]["heldout_loss"]) for r in rows):
        sys.exit(f"G2: evaluations at {[r['step'] for r in rows]}, or a loss that is not finite")
    start = [x["history"][0]["heldout"]["top1"]["mean"] for x in (mine, ref)]
    loss = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, ref)]
    if abs(start[0] - start[1]) > START or abs(loss[0] - loss[1]) > START:
        sys.exit(f"G2: the run does not start as T does: new people matched {start}, held-out loss {loss}")
    text = Path(log).read_text(errors="replace")
    if not re.search(r"^DONE$", text, re.M) or LINE not in text or "batch size 64 (stage 404)" not in text or "reconstruction only" in text:
        sys.exit("G2: the log lacks DONE, the head's line or the batch size, or is an autoencoder's")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) projected ([0-9.eE+-]+)", text, re.M)}
    if 50 not in train or steps not in train:
        sys.exit("G2: a line of the training loss is missing")
    if not train[steps] <= train[50] * HALF:
        sys.exit(f"G2: the training loss does not halve: {train[50]:.3f} at step 50, {train[steps]:.3f} at the end")
    use = lambda x: [{"step": r["step"], "held-out loss of the 512": r["heldout"]["heldout_loss"], "new people matched": r["heldout"]["top1"]["mean"], "training people matched": r["heldout"]["train_top1"]["mean"],
                      "directions in use": float(np.mean(list(r["heldout"]["effective_rank"].values())))} for r in x["history"]]
    Path(out).write_text(json.dumps({"seed": int(seed), "start, H and T": start, "training": {"first": train[50], "last": train[steps]}, "how straight the head is (R2)": rows[-1]["projector_linear_r2"], "curve": use(mine), "T's curve": use(ref)}, indent=1))
    e, t = use(mine)[-1], use(ref)[-1]
    print(f"seed {seed}: settings as T's but for the head; matching loss in training {train[50]:.3f} -> {train[steps]:.3f}; at the end new people matched {e['new people matched']:.3f} (T {t['new people matched']:.3f}), directions in use {e['directions in use']:.1f} (T {t['directions in use']:.1f})")


def people(export, bank):
    with np.load(export) as d:
        got = {s: d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")}
    if not all(np.array_equal(got[s], np.load(Path(bank) / f"{s}_ids.npy", allow_pickle=True).astype(str)) for s in got):
        sys.exit("G3: the code has other people than the scans")
    train, new = set(got["train"]), set(got["val"]) | set(got["test"])
    if train & new or (len(train), len(new)) != (TRAIN, NEW):
        sys.exit(f"G3: {len(train & new)} new people were trained on; {len(train)} training people, {len(new)} new")
    print(f"G3: {len(train)} training people, {len(new)} new, 0 in both")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"run": run, "people": people}[what](*rest)

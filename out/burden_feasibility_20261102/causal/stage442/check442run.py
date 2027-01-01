"""Stage 442, inside the training job: group numbers only.
  python check442run.py table TABLE BANK                                                  the scanner table is of this bank's people, in its order
  python check442run.py run REPORT LOG SOURCE_REPORT ARM SEED STEPS EVERY OUT.json        the run against the saved run that it continues
  python check442run.py people EXPORT BANK                                                the code's people are the scans', none of them in two sets"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

NEW = {"CF": {"move": "True", "look": "strong", "same_code": "0"}, "AF": {"move": "True", "look": "strong", "same_code": "auto"}, "AP": {"move": "True", "look": "strong", "same_code": "0"}, "CS": {"move": "False", "look": "None", "same_code": "0"}}
OFF = {"continue_from": "None", "scanner_batches": "None", "move": "False", "look": "None", "same_code": "0", "batch_size": "None"}
FREE = ("out", "steps", "every", "resume_every", "continue_from", "scanner_batches", *NEW["CF"])
CLOSE = 5e-3


def table(path, bank):
    with np.load(path) as f:
        for s in ("train", "val"):
            ids = np.load(Path(bank) / f"{s}_ids.npy", allow_pickle=True).astype(str)
            if hashlib.sha256("\n".join(ids).encode()).hexdigest() != str(f[f"ids_sha_{s}"]) or len(ids) != len(f[s]):
                sys.exit(f"the scanner table is not of these people ({s})")


def run(report, log, source, arm, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, ref = (json.loads(Path(f).read_text()) for f in (report, source))
    a, b = {**OFF, **mine["args"]}, {**OFF, **ref["args"]}
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in FREE and str(a.get(k)) != str(b.get(k))}
    wrong |= {k: a.get(k) for k, v in NEW[arm].items() if str(a.get(k)) != v}
    if wrong or str(a["seed"]) != seed or (a["scanner_batches"] != "None") != (arm == "CS") or Path(a["continue_from"]).parent != Path(b["out"]) or (int(a["steps"]), int(a["every"])) != (steps, every):
        sys.exit(f"the run's settings are not the rules': {wrong}")
    auto, rows, last = arm in ("AF", "AP"), mine["history"], ref["history"][-1]
    score = lambda r: r["heldout_recon"] if auto else r["heldout"]["heldout_loss"]
    if [r["step"] for r in rows] != sorted({*range(0, steps + 1, every), steps}) or not all(math.isfinite(score(r)) for r in rows):
        sys.exit("an evaluation is missing or not finite")
    if abs(score(rows[0]) - score(last)) > CLOSE * max(1, abs(score(last))):
        sys.exit(f"it does not start as the saved network ends: loss on new people {score(rows[0]):.5f} and {score(last):.5f}")
    text = Path(log).read_text(errors="replace")
    line = r"^one scanner group a batch: " if arm == "CS" else r"^disturbances \(stage 442\).*look gamma 0.5, bias 0.2, blur 1, noise 0.1"
    if not re.search(line, text, re.M) or not re.search(r"^DONE$", text, re.M) or not re.search(r"^continued from a saved network of step", text, re.M):
        sys.exit("a line of its log is missing")
    weight = re.search(r"^two-versions penalty: weight ([0-9.]+), 0.7 x .*\(([0-9.]+)\)$", text, re.M)
    if (weight is None) != (arm != "AF"):
        sys.exit("the penalty's weight is not what the rules say")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)" if auto else r"^step +(\d+) global ([0-9.eE+-]+)", text, re.M)}
    end = max(train)
    matched = lambda r: r["heldout"]["top1"]["mean"]
    Path(out).write_text(json.dumps({"arm": arm, "seed": int(seed), "penalty": weight and {"weight": float(weight[1]), "loss before": float(weight[2])}, "training": {"first": train[50], "last": train[end]}, "curve": [{"step": r["step"], "loss on new people": score(r), "new people matched": matched(r), "training people matched": r["heldout"]["train_top1"]["mean"],
                                                                                         "directions in use": float(np.mean(list(r["heldout"]["effective_rank"].values())))} for r in rows]}, indent=1))
    print(f"{arm}, seed {seed}: starts as the saved network ({score(last):.4f}, {score(rows[0]):.4f}); training loss {train[50]:.3f} -> {train[end]:.3f}; loss on new people {score(rows[-1]):.4f}; new people matched {matched(rows[0]):.3f} -> {matched(rows[-1]):.3f}" + (f"; penalty weight {weight[1]}" if weight else ""))


def people(export, bank):
    with np.load(export) as d:
        got = {s: d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")}
    if not all(np.array_equal(got[s], np.load(Path(bank) / f"{s}_ids.npy", allow_pickle=True).astype(str)) for s in got):
        sys.exit("the code has other people than the scans")
    every = np.concatenate(list(got.values()))
    if len(set(every)) != len(every):
        sys.exit("a person is in two sets")
    print(f"code of {len(every)} people, none in two sets")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"table": table, "run": run, "people": people}[what](*rest)

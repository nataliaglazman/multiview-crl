"""Stage 438 (rules: causal/stage438/RULES.md): gates G2 and G3, inside the training job. After stage 424's tune424.py. Prints and writes group numbers and counts only.

  python check438.py run REPORT LOG REFERENCE_REPORT T|AE a|b SEED STEPS EVERY OUT.json     G2: the run against the paper-split final run of the same set-up and seed
  python check438.py people EXPORT.npz BANK SPLIT_FOLDER                                    G3: no test person of the split among the training people
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

# what the reference run itself must be (T: stage 404's set-up D; AE: stage 353's set-up C)
REFERENCE = {"T": {"batch_size": "64", "code_neighbours": "63", "recon_only": "False", "lr": "None", "tau": "None"}, "AE": {"recon_only": "True", "uniform": "True", "lr": "0.0003"}}
OPTIONS = {"batch_size": "None"}  # an option that stage 353's trainer did not have; the run must record it as not set
TRAIN, NEW, HALF = 1121, 272, 0.5


def run(report, log, reference, model, split, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, ref = (json.loads(Path(f).read_text()) for f in (report, reference))
    a, b = mine["args"], {**OPTIONS, **ref["args"]}
    off = {k: b.get(k) for k, v in REFERENCE[model].items() if str(b.get(k)) != v}
    if off or (b["steps"], b["every"], b["seed"], Path(b["bank"]).name) != (str(steps), str(every), seed, "bank_n4_96") or "stage418n2" in b["bank"]:
        sys.exit(f"G2: the reference run is not the rules' one: {off}, {b['steps']} steps, seed {b['seed']}")
    want = {**b, "out": a["out"], "bank": a["bank"]}
    wrong = {k: (a.get(k), want.get(k)) for k in sorted(set(a) | set(want)) if str(a.get(k)) != str(want.get(k))}
    if wrong or not a["bank"].endswith(f"stage418n2/{split}/bank_n4_96"):
        sys.exit(f"G2: the run differs from its reference in more than its scans and its folder: {wrong}, {a['bank']}")
    rows, auto = mine["history"], model == "AE"
    held = [r["heldout_recon"] if auto else r["heldout"]["heldout_loss"] for r in rows]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or not all(math.isfinite(x) for x in held):
        sys.exit(f"G2: evaluations at {[r['step'] for r in rows]}, or a loss that is not finite")
    text = Path(log).read_text(errors="replace")
    if not re.search(r"^DONE$", text, re.M):
        sys.exit("G2: the log has no DONE")
    train = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)" if auto else r"^step +(\d+) global ([0-9.eE+-]+)", text, re.M)}
    if 50 not in train or steps not in train:
        sys.exit("G2: a line of the training loss is missing")
    if not train[steps] <= train[50] * HALF:
        sys.exit(f"G2: the training loss does not halve: {train[50]:.3f} at step 50, {train[steps]:.3f} at the end")
    for line, due in {"batch size 64 (stage 404)": not auto, "learning rate 0.0003 (stage 353)": auto, "reconstruction only (stage 222 A": auto}.items():
        if (line in text) != due:
            sys.exit(f"G2: the log {'lacks' if due else 'holds'}: {line}")
    Path(out).write_text(json.dumps({"model": model, "split": split, "seed": int(seed), "training": {"first": train[50], "last": train[steps]},
                                     "curve": [{"step": r["step"], "loss on new people": x, "new people matched": r["heldout"]["top1"]["mean"], "training people matched": r["heldout"]["train_top1"]["mean"],
                                                "directions in use": float(np.mean(list(r["heldout"]["effective_rank"].values())))} for r, x in zip(rows, held)]}, indent=1))
    print(f"{model}, split {split}, seed {seed}: settings as the paper-split run's; {'rebuild' if auto else 'matching'} loss in training {train[50]:.3f} -> {train[steps]:.3f}; at the end loss on new people {held[-1]:.3f}, "
          f"new people matched {rows[-1]['heldout']['top1']['mean']:.3f}")


def people(export, bank, split):
    """The code's people are the scans', in their order; the split's scored people are its test people, and none of them, nor any other new person, was trained on."""
    with np.load(export) as d:
        got = {s: d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")}
    if not all(np.array_equal(got[s], np.load(Path(bank) / f"{s}_ids.npy", allow_pickle=True).astype(str)) for s in got):
        sys.exit("G3: the code has other people than the scans")
    with np.load(Path(split) / "local/people.npz") as d:
        scored = np.load(Path(split) / "ids.npy").astype(str)[d["rows"][d["held"].astype(bool)]]
    train, new, both = set(got["train"]), set(got["test"]), len(set(got["train"]) & (set(got["test"]) | set(got["val"]) | set(scored)))
    if both or set(scored) != new or (len(train), len(got["train"]), len(new), len(got["test"])) != (TRAIN, TRAIN, NEW, NEW):
        sys.exit(f"G3: {both} new people were trained on; {len(train)} training people, {len(new)} test people, {len(set(scored) & new)} of {len(set(scored))} scored people among them")
    print(f"G3: {len(train)} training people, {len(new)} test people, 0 in both")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    {"run": run, "people": people}[what](*rest)

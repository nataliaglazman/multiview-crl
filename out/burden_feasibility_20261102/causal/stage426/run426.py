"""Stage 426 (rules: RULES.md): F16's training in one parcel with one addition. On PYTHONPATH first: this folder's trainer/ (stage 420's warm.py and local420.py, stage 415's local415.py, stage 418's fly418.py; copies).
  python run426.py task gPP CUTS BANK OUT.npz                                        arm T, before training: the parcel's patterns, from the training people (gate G5)
  python run426.py train S|T gPP CUTS BANK_2MM BANK RUN cold STEPS EVERY ...         stage 330's window330.py, unchanged, around the trainer copy
S426_BOXES: boxes426.npz; S426_TASK: T's file; S426_F16: F16's report, for the check before the first step; S426_STOP: a file that, once there, ends every run of the job. S426_WEIGHT: 0 in gate G1 only."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "stage330"))
import window330 as W  # noqa: E402

SHAS = {"warm": "554f7c5bbcae", "local420": "0cfa93ab9ce8", "local415": "97ef4359c192", "fly418": "299c41162b95"}
WINDOW_SHA, NAMES = "4ae52d88c660", {"S": "own16w4", "T": "fine16w4"}
TOP1, LOSS = .01, .005  # gate G2, step 0


def checked():
    import importlib

    have = {k: hashlib.sha256(Path(importlib.import_module(k).__file__).read_bytes()).hexdigest()[:12] for k in SHAS}
    window = hashlib.sha256(Path(W.__file__).read_bytes()).hexdigest()[:12]
    if have != SHAS or window != WINDOW_SHA:
        raise SystemExit(f"REFUSED: other files than the checked ones: {have}, window330.py {window}")


def task(region, cuts, bank, out):
    import detail426
    import numpy as np
    import warm

    checked()
    W.replace(warm, cuts, "F16", region)
    with np.load(os.environ["S426_BOXES"]) as d:
        clear, mask = d[f"{region}_clear"], d[f"{region}_mask"]
    train = warm.Bank(bank, "train", "t1", None, False, real=True)
    outside = train.images([0], "cpu")[:, 0].numpy()[:, ~mask]
    if outside.any() or (clear & ~mask).any():
        raise SystemExit("REFUSED: the window and the boxes file do not fit")
    note = detail426.make(train, clear, warm.jitter, 3.0, 3.0, warm.pick_device(), out)
    print("TASK", region, json.dumps(note), flush=True)
    if "refused" in note:
        raise SystemExit(f"G5 FAILS, {region}: {note['refused']}")


def first(report, old):
    """Gate G2 before the first step: how far this start is from F16's."""
    a, b = (json.loads(Path(f).read_text())["history"][0]["heldout"] for f in (report, old))
    far = {"matched": abs(a["top1"]["mean"] - b["top1"]["mean"]), "loss": abs(a["heldout_loss"] - b["heldout_loss"])}
    return far, far["matched"] <= TOP1 and far["loss"] <= LOSS


def watched(say, run):
    old, stop = os.environ.get("S426_F16"), os.environ.get("S426_STOP")

    def out(*words, **more):
        say(*words, **more)
        line = " ".join(map(str, words))
        why = None
        if old and re.match(r"step +0 val ", line):
            far, good = first(Path(run) / "report.json", old)
            say(f"step 0 against F16: matched {far['matched']:.4f}, held-out loss {far['loss']:.5f} apart", flush=True)
            why = None if good else f"G2: step 0 is not F16's: {far}"
        elif re.match(r"step +\d+ .*\b(global|small) (nan|-?inf)", line):
            why = "a loss is not finite"
        if why and stop:
            Path(stop).write_text(f"{Path(run).name}: {why}\n")
        if why or stop and line.startswith("step") and Path(stop).exists():
            raise SystemExit(f"THE JOB STOPS: {why or Path(stop).read_text().strip()}")
    return out


def train(arm, region, cuts, coarse, arguments):
    import add426
    import detail426
    import warm

    checked()
    run, weight = arguments[1], float(os.environ.get("S426_WEIGHT", 4))
    after = lambda flag: arguments[arguments.index(flag) + 1]
    if f"_{NAMES[arm]}_" not in Path(run).name or (after("--jitter"), after("--rotate"), after("--content-units")) != ("3", "3", "32"):
        raise SystemExit(f"REFUSED: {Path(run).name} is not named for arm {arm}, or other settings than F16's")
    if weight != 4 and "_G1_" not in Path(run).name:
        raise SystemExit("REFUSED: another weight than 4 outside gate G1")
    got = detail426.load(os.environ["S426_TASK"]) if arm == "T" else ()
    add426.switch_on(arm, weight, region, os.environ["S426_BOXES"], *got)
    warm.print = watched(print, run)
    W.TRAINER_SHA = SHAS["warm"]
    return W.train("F16", region, cuts, coarse, arguments)


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    sys.exit(task(*a) if what == "task" else train(*a[:4], a[4:]) if what == "train" else f"REFUSED: {what}")

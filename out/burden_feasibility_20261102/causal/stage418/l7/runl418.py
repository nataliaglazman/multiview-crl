"""Stage 418, yardstick 3 (rules: RULES_L7.md): attempt L's arm 2, whose code must say the 253 measures instead of the local detail.
  python runl418.py train TARGETS BANK RUN cold STEPS EVERY ...    stage 415's warm.py and local415.py (copies in this folder, byte for byte) first on PYTHONPATH; S415_BOXES names the boxes
  python runl418.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json     the run is stage 415's but for its aim; writes its curves"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

TRAINERS, LOCAL_SHA = {"match": "f08825ef319e", "nomatch": "409493ffd1f1"}, "97ef4359c192"
HALF_RIGHT, LOOK_AT = .5, 2500


def named(run):
    """(which trainer, weight of the small matches), from the run's name."""
    found = re.search(r"_labels418_(match|nomatch)_c512_20k_j1p5_", Path(run).name)
    if not found:
        raise SystemExit(f"REFUSED: {run} is not a run of yardstick 3")
    return found[1], 0.0


def watched(say, run, at, match):
    """The trainer's print, which also ends a run that rule 6 stops."""
    def out(*words, **more):
        say(*words, **more)
        line = " ".join(map(str, words))
        found = re.match(rf"step +{at} val .*?top-1@32 ([0-9.]+)", line)
        why = "a loss is not finite" if re.match(r"step +\d+ .*\b(global|small) (nan|-?inf)", line) else f"at step {at} the match among 32 is {found[1]}, below a half" if match and found and not float(found[1]) >= HALF_RIGHT else None
        if why:
            Path(f"{run}.stopped").write_text(why + "\n")
            raise SystemExit(f"RULE 6 STOPS THIS RUN: {why}")
    return out


def train(targets, *arguments):
    import importlib.util
    import os

    bank, run = arguments[0], Path(arguments[1])
    after = lambda flag: arguments[arguments.index(flag) + 1]
    kind, _ = named(run)
    file = Path(__file__).with_name("warm.py" if kind == "match" else "warm_nomatch.py")
    spec = importlib.util.spec_from_file_location("warm", file)
    warm = importlib.util.module_from_spec(spec)
    sys.modules["warm"] = warm
    spec.loader.exec_module(warm)
    import local415
    import region305
    import say418

    sha = lambda m: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:12]
    if (sha(warm), sha(local415)) != (TRAINERS[kind], LOCAL_SHA) or "--cut-residual" not in arguments or (after("--jitter"), after("--rotate")) != ("1.5", "3") or {"--shared-jitter", "--imix"} & set(arguments):
        raise SystemExit(f"REFUSED: trainer {sha(warm)}, {sha(local415)}, run {run.name}, or moves that are not stage 415's")
    ids = np.load(f"{bank}/train_ids.npy", allow_pickle=True).astype(str)
    with np.load(targets) as d:
        labels, there, who = d["labels"], d["there"], str(d["ids"])
    if who != hashlib.sha256("\n".join(ids).encode()).hexdigest() or len(labels) != len(ids):
        raise SystemExit("REFUSED: labels of other people")
    edge, notes = np.load(f"{bank}/train_t1.npy", mmap_mode="r").shape[1], {}
    warm.Bank = say418.noting(region305.region_bank(warm.Bank, np.ones((edge,) * 3, bool)), notes)
    warm.print = watched(print, run, int(os.environ.get("S418_LOOK", LOOK_AT)), kind == "match")
    say418.switch_on(labels, there, notes)
    sys.argv = [str(file), *arguments]
    return warm.main()


def losses(log):
    return [tuple(map(float, m)) for m in re.findall(r"^parts of small: matches ([0-9.]+) aim T1 ([0-9.]+) FLAIR ([0-9.]+)", Path(log).read_text(errors="replace"), re.M)]


def check(report, log, partner, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    small = named(a["out"])[1]
    base, had = ("_predict0_small256w4_c512_", "4.0") if small else ("_predict0_c512_", None)   # stage 415's run, or stage 333's with the usual match only
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in ("out", "small_matches", "every") and str(a.get(k)) != str(b.get(k))}
    if wrong or a.get("small_matches") != "1.0" or b.get("small_matches") != had or str(a.get("seed")) != seed or base not in b["out"]:
        sys.exit(f"the run differs from its base in more than its aim: {wrong}, seed {a.get('seed')}")
    if [r["step"] for r in mine["history"]] != list(range(0, steps + 1, every)):
        sys.exit("an evaluation is missing")
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if abs(start[0] - start[1]) > .002:
        sys.exit(f"another start: held-out loss {start}")
    row = lambda r: {"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "matched, training people": r["heldout"]["train_top1"]["mean"], "effective_rank": r["heldout"]["effective_rank"], "small": r.get("small")}
    curve, parts = [row(r) for r in mine["history"]], losses(log)
    if not all(math.isfinite(r["heldout_loss"]) for r in curve) or not parts:
        sys.exit("a loss is missing or not finite")
    Path(out).write_text(json.dumps({"seed": int(seed), "curve": curve, "partner": [row(r) for r in other["history"]], "small matches, aim T1, aim FLAIR": {"first 50 steps": parts[0], "last 50 steps": parts[-1]}}, indent=1))
    print(f"small matches, aim T1, aim FLAIR: first 50 steps {parts[0]}, last 50 {parts[-1]}; matched {curve[-1]['matched']:.3f}, its base's {other['history'][-1]['heldout']['top1']['mean']:.3f}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": check}[what](*rest))

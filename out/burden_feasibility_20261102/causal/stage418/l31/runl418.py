"""Stage 418, attempt 31b (rules: RULES_attempt31.md): attempt L's L2, whose codes say their own scan's local detail AS THE SCAN IS, before the move.
  python runl418.py rest ADNI OUT.npz      which of the 431 people outside training have no brain measures (stays on the cluster)
  python runl418.py train TARGETS BANK RUN cold STEPS EVERY ...    stage 415's warm.py and local415.py (copies in this folder, byte for byte) first on PYTHONPATH; S415_BOXES names the boxes
  python runl418.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json     the run is stage 415's but for its aim; writes its curves"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

TRAINER_SHA, LOCAL_SHA = "f08825ef319e", "97ef4359c192"
AIMS = {"local": "local", "plain": "plain"}   # what the aim is made of
HALF_RIGHT, LOOK_AT = .5, 2500


def named(run):
    """(targets, weight of the small matches), from the run's name."""
    found = re.search(r"_aim(local)418_small256w([0])_stillown_c512_20k_j1p5_", Path(run).name)
    if not found:
        raise SystemExit(f"REFUSED: {run} is not a run of attempt L")
    return AIMS[found[1]], float(found[2])


def watched(say, run, at):
    """The trainer's print, which also ends a run that rule 6 stops."""
    def out(*words, **more):
        say(*words, **more)
        line = " ".join(map(str, words))
        found = re.match(rf"step +{at} val .*?top-1@32 ([0-9.]+)", line)
        why = "a loss is not finite" if re.match(r"step +\d+ .*\b(global|small) (nan|-?inf)", line) else f"at step {at} the match among 32 is {found[1]}, below a half" if found and not float(found[1]) >= HALF_RIGHT else None
        if why:
            Path(f"{run}.stopped").write_text(why + "\n")
            raise SystemExit(f"RULE 6 STOPS THIS RUN: {why}")
    return out


def train(targets, *arguments):
    import os

    import aim418
    import fly418
    import local415
    import region305
    import still31
    import warm

    sha = lambda m: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()[:12]
    bank, run = arguments[0], Path(arguments[1])
    after = lambda flag: arguments[arguments.index(flag) + 1]
    kind, small = named(run)
    if (sha(warm), sha(local415)) != (TRAINER_SHA, LOCAL_SHA) or "--cut-residual" not in arguments or (after("--jitter"), after("--rotate")) != ("1.5", "3") or {"--shared-jitter", "--imix"} & set(arguments):
        raise SystemExit(f"REFUSED: trainer {sha(warm)}, {sha(local415)}, run {run.name}, or moves that are not stage 415's")
    with np.load(targets) as d:
        there, who = str(d["aim"]), str(d["ids"])
        flies = [fly418.Fly({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}) for v in range(2)]
    ids = np.load(f"{bank}/train_ids.npy", allow_pickle=True).astype(str)
    if there != kind or who != hashlib.sha256("\n".join(ids).encode()).hexdigest() or flies[0].shape != np.load(f"{bank}/train_t1.npy", mmap_mode="r").shape[1:]:
        raise SystemExit(f"REFUSED: targets of kind {there}, or of other people")
    edge = np.load(f"{bank}/train_t1.npy", mmap_mode="r").shape[1]
    warm.Bank = region305.region_bank(warm.Bank, np.ones((edge,) * 3, bool))
    warm.print = watched(print, run, int(os.environ.get("S418_LOOK", LOOK_AT)))
    kept = [] if "_mymove_" in run.name else None
    if kept is not None:
        aim418.cross(warm, kept)
    lines = None
    if "_shared_" in run.name:
        with np.load(Path(targets).with_name("shared_local.npz")) as d:
            if str(d["ids"]) != who:
                raise SystemExit("REFUSED: lines of other people")
            lines = [(d[f"w_{v}"], d[f"b_{v}"]) for v in range(2)]
    people = {}
    for name, split in (("training people", "train"), ("other people", "val")):   # the same number of each, spread over the lists
        scans = [np.load(f"{bank}/{split}_{v}.npy", mmap_mode="r") for v in ("t1", "flair")]
        few = np.linspace(0, len(scans[0]) - 1, min(128, len(scans[0]))).astype(int)
        people[name] = [np.asarray(x[few], np.float32) for x in scans]
    aim418.switch_on(small, flies, kept, lines, people)
    with np.load(Path(targets).with_name("rest31.npz")) as d:
        if str(d["ids"]) != who:
            raise SystemExit("REFUSED: rows of other people")
        rows = d["rows"]
    outside, held = [np.concatenate([np.load(f"{bank}/{s}_{v}.npy", mmap_mode="r") for s in ("val", "test")])[rows].astype(np.float32) for v in ("t1", "flair")], []
    still31.keep_clean(held)
    local415.SmallMatches = still31.still(local415.SmallMatches, held, outside, int(arguments[4]), int(arguments[3]), run, alike=True)
    print(f"attempt 31: each code says its own scan's numbers AS THE SCAN IS, before the move; error on {len(rows)} people", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


def others(A, out):
    """The people outside training who are not among the 272 scored ones."""
    import read384 as Q

    A = Path(A)
    p = Q.people_of(A / "stage418u", "all")
    scored, n = p.rows[p.held], len(np.load(A / "bank_n4_96/train_ids.npy", allow_pickle=True))
    rows = np.setdiff1d(np.arange(n, 1552), scored) - n
    if (n, len(scored), len(rows)) != (1121, 272, 159) or scored.min() < n:
        raise SystemExit(f"REFUSED: {n} training people, {len(scored)} scored, {len(rows)} others")
    ids = np.load(A / "bank_n4_96/train_ids.npy", allow_pickle=True).astype(str)
    np.savez(out, rows=rows, ids=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    print("159 people outside training without measures", flush=True)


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
    Path(out).write_text(json.dumps({"seed": int(seed), "curve": curve, "partner": [row(r) for r in other["history"]], "small matches, aim T1, aim FLAIR": {"first 50 steps": parts[0], "last 50 steps": parts[-1]}, "second task on unmoved scans": re.findall(r"^second task on unmoved scans, (.*)$", Path(log).read_text(errors="replace"), re.M)}, indent=1))
    print(f"small matches, aim T1, aim FLAIR: first 50 steps {parts[0]}, last 50 {parts[-1]}; matched {curve[-1]['matched']:.3f}, its base's {other['history'][-1]['heldout']['top1']['mean']:.3f}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": check, "rest": others}[what](*rest))

"""Stage 477 (RULES.md): one contrastive network on stage 355's scans with 32 spots, with one extra task.
  python run477.py train ARM BANK RUN cold STEPS EVERY ...                          job_train477.sh sets PYTHONPATH; S477_TARGETS: the folder of the tasks' patterns; S415_BOXES: stage 212's boxes
  python run477.py check ARM SEED REPORT LOG PARTNER_REPORT STEPS EVERY OUT.json    the run is stage 364's but for its task; writes its curves (group numbers)
  python run477.py name ARM SEED

A: the paper's fine-detail task, its own code (stage 418, l1). B: the paper's small matches, its own code (stage 415). C: 128 local patterns and 384 of three levels, of the scan before its move.
D: A's patterns, of the scan before its move (stage 418, l31). In A, C and D the task's error on the 431 other people is worked out at every save: nothing is drawn or trained there."""
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

TAGS = {"A": "aimlocal418_small256w0", "B": "small256w4", "C": "aimlevels477_small256w0_stillown", "D": "aimlocal418_small256w0_stillown"}
NAME = "adni_n4_96_spots32_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}"
SHAS = {"warm": "f08825ef319e", "local415": "97ef4359c192", "region305": "502d51356a57", "fly418": "299c41162b95", "still31": "c1dc4343b39a"}
AIM = {"A": "fe05ec311646", "C": "a5887a0f0fba", "D": "a5887a0f0fba"}
HALF_RIGHT, START = .5, .002


def name(arm, seed):
    return NAME.format(TAGS[arm] + "_", seed)


def partner(seed):
    return NAME.format("", seed)


def sha(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()[:12]


def watched(say, run, at):
    """The trainer's print, which also ends a run whose loss is not finite, or whose match among 32 is not above a half at step `at`."""
    def out(*words, **more):
        say(*words, **more)
        line = " ".join(map(str, words))
        found = re.match(rf"step +{at} val .*?top-1@32 ([0-9.]+)", line)
        why = "a loss is not finite" if re.match(r"step +\d+ .*\b(global|small) (nan|-?inf)", line) else f"at step {at} the match among 32 is {found[1]}" if found and not float(found[1]) > HALF_RIGHT else None
        if why:
            Path(f"{run}.stopped").write_text(why + "\n")
            raise SystemExit(f"CHECK 1 STOPS THIS RUN: {why}")
    return out


def train(arm, *arguments):
    import local415
    import region305
    import warm

    bank, run = arguments[0], Path(arguments[1])
    after = lambda flag: arguments[arguments.index(flag) + 1]
    if run.name != name(arm, after("--seed")) or Path(bank).name != "bank_spots32" or "--cut-residual" not in arguments or (after("--jitter"), after("--rotate")) != ("1.5", "3") or {"--shared-jitter", "--imix", "--recon-only"} & set(arguments):
        raise SystemExit(f"REFUSED: {run.name} is not the run of arm {arm}, or its settings are not stage 364's")
    warm.print = watched(print, run, int(os.environ.get("S477_LOOK", 4000)))
    if arm == "B":
        import whole415

        if (sha(warm), sha(local415)) != (SHAS["warm"], SHAS["local415"]):
            raise SystemExit("REFUSED: not stage 415's trainer")
        return whole415.train("4", *arguments)

    import aim418
    import fly418
    import levelfly477
    import still31
    import torch

    have = {m.__name__: sha(m) for m in (warm, local415, region305, fly418, still31)} | {"aim418": sha(aim418)}
    if have != SHAS | {"aim418": AIM[arm]}:
        raise SystemExit(f"REFUSED: other modules than arm {arm}'s: {have}")
    targets = Path(os.environ["S477_TARGETS"])
    files = [targets / "targets_local.npz", *([targets / "targets_levels.npz"] if arm == "C" else [])]
    who, edge = np.load(f"{bank}/train_ids.npy", allow_pickle=True).astype(str), np.load(f"{bank}/train_t1.npy", mmap_mode="r").shape[1:]
    for f in files:
        with np.load(f) as d:
            if str(d["ids"]) != hashlib.sha256("\n".join(who).encode()).hexdigest() or tuple(d["shape_0"]) != edge:
                raise SystemExit("REFUSED: patterns of other people or of scans of another size")
    flies = levelfly477.pair(*files) if arm == "C" else levelfly477.of(files[0], fly418.Fly)
    warm.Bank = region305.region_bank(warm.Bank, np.ones(edge, bool))
    aim418.switch_on(0.0, flies)
    task, held = local415.SmallMatches, []
    still31.keep_clean(held)
    others = [np.concatenate([np.load(f"{bank}/{s}_{v}.npy", mmap_mode="r") for s in ("val", "test")]).astype(np.float32) for v in ("t1", "flair")]
    Still = still31.still(task, held, others, int(arguments[4]), int(arguments[3]), run, alike=True)

    class After(Still):
        """The paper's own task, untouched; only its error on the other people is looked at."""

        aims = task.aims

        def __init__(self, *rest):
            super().__init__(*rest)
            self.register_buffer("done", torch.zeros((), dtype=torch.long))

        def watch(self, encoders):
            super().watch(encoders)
            self.nets = tuple(encoders)

        def forward(self, pair):
            out = super().forward(pair)
            self.done += 1
            return out

    local415.SmallMatches = After if arm == "A" else Still
    print(f"stage 477, arm {arm}: {flies[0].matrix.shape[1]} numbers a scan type ({flies[0].kind}), of its own scan {'after' if arm == 'A' else 'before'} the move; error on {len(others[0])} other people", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


def check(arm, seed, report, log, partner_report, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner_report))
    a, b, text = mine["args"], other["args"], Path(log).read_text(errors="replace")
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in ("out", "small_matches") and str(a.get(k)) != str(b.get(k))}
    if wrong or a.get("small_matches") != ("4.0" if arm == "B" else "1.0") or b.get("small_matches") is not None or str(a["seed"]) != seed or (Path(a["out"]).name, Path(b["out"]).name) != (name(arm, seed), partner(seed)):
        sys.exit(f"the run differs from stage 364's in more than its task: {wrong}, seed {a.get('seed')}, {a.get('small_matches')}, {b.get('small_matches')}")
    if [r["step"] for r in mine["history"]] != list(range(0, steps + 1, every)):
        sys.exit("an evaluation is missing")
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if abs(start[0] - start[1]) > START:
        sys.exit(f"another start: held-out loss {start}")
    row = lambda r: {"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "among 32": r["heldout"]["top1_32"], "matched": r["heldout"]["top1"]["mean"], "matched, training people": r["heldout"]["train_top1"]["mean"], "small": r.get("small")}
    curve = [row(r) for r in mine["history"]]
    loss = {int(m[1]): (float(m[2]), float(m[3])) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+) small ([0-9.eE+-]+)", text, re.M)}
    look = next((r for r in curve if r["step"] == int(os.environ.get("S477_LOOK", 4000))), None)
    if steps not in loss or not all(math.isfinite(v) for x in loss.values() for v in x) or not all(math.isfinite(r["heldout_loss"]) for r in curve) or look is None or not look["among 32"] > HALF_RIGHT:
        sys.exit("a loss is missing or not finite, or the match is not above a half")
    found = {"arm": arm, "seed": int(seed), "curve": curve, "partner": [row(r) for r in other["history"]], "losses, step 50 and last": [loss[min(loss)], loss[steps]]}
    if arm != "B":
        parts = [tuple(map(float, m)) for m in re.findall(r"^parts of small: matches [0-9.]+ aim T1 ([0-9.]+) FLAIR ([0-9.]+)", text, re.M)]
        errors = json.loads(Path(f"{a['out']}.errors.json").read_text())
        if not parts or sorted(map(int, errors)) != list(range(every, steps + 1, every)):
            sys.exit("the task's error is missing")
        found |= {"task's error, training people, moved scans: first and last 50 steps": [parts[0], parts[-1]], "task's error, other people, scans as they are": errors}
    Path(out).write_text(json.dumps(found, indent=1))
    more = "right in a small match, others and training people: {:.3f}, {:.3f}".format(*(curve[-1]["small"][k]["right"] for k in ("validation", "training"))) if arm == "B" else f"task's error T1, FLAIR: training {parts[-1]}, others {[round(x, 3) for x in errors[str(steps)]]}"
    print(f"matched {curve[-1]['matched']:.3f} (partner {found['partner'][-1]['matched']:.3f}); {more}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    print(name(*rest)) if what == "name" else sys.exit({"train": train, "check": check}[what](*rest))

"""Stage 432 (rules: causal/stage432/NOTES.md): stage 333's whole-scan training with this stage's trainer.
  python whole432.py train BANK RUN cold STEPS EVERY ...      this folder's warm.py first on PYTHONPATH, then stages 305 and 333
  python whole432.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json      the run is stage 344's but for what its codes draw; does it train normally?"""
import json
import math
import re
import sys
from pathlib import Path

TRAINER_SHA = "c401261905ec"  # this stage's warm.py
MAY_DIFFER, START, FALLS = {"out", "recon_other", "resume_every"}, .002, .75


def train(*arguments):
    import whole333 as W

    if ("--recon-other" in arguments) != ("_drawsother_" in Path(arguments[1]).name):
        raise SystemExit(f"REFUSED: {arguments[1]} is not named for what its codes draw")
    W.TRAINER_SHA = TRAINER_SHA
    return W.train(list(arguments))


def check(report, log, partner, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in MAY_DIFFER and str(a.get(k)) != str(b.get(k))}
    if wrong or str(a.get("recon_other")) != "True" or str(b.get("recon_other", "False")) != "False" or str(b.get("recon_only")) != "True" or str(a.get("seed")) != seed:
        sys.exit(f"the run differs from stage 344's in more than what the codes draw: {wrong}, {a.get('recon_other')}, seed {a.get('seed')}")
    rows, start = mine["history"], [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or abs(start[0] - start[1]) > START:
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, held-out matching loss before training {start}")
    line = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)", Path(log).read_text(errors="replace"), re.M)}
    held = [r["heldout_recon"] for r in rows]
    if 50 not in line or steps not in line or not all(math.isfinite(x) for x in [*held, *line.values()]):
        sys.exit("a loss is missing or not finite")
    normal = line[steps] <= FALLS * line[50] and min(held[1:]) <= FALLS * held[0]
    low = min(range(1, len(held)), key=held.__getitem__)
    Path(out).write_text(json.dumps({"seed": int(seed), "held-out drawing loss": {str(r["step"]): r["heldout_recon"] for r in rows}, "training": {str(k): line[k] for k in sorted(line) if k == 50 or k % every == 0}, "trains normally": normal,
                                     "stage 344, held-out": {str(r["step"]): r["heldout_recon"] for r in other["history"]}, "matched among validation people, end": rows[-1]["heldout"]["top1"]["mean"]}, indent=1))
    print(f"drawing loss in training {line[50]:.3f} to {line[steps]:.3f}, on validation people {held[0]:.3f} to {held[-1]:.3f} (lowest {held[low]:.3f} at step {rows[low]['step']}); stage 344's {other['history'][-1]['heldout_recon']:.3f}; "
          + ("TRAINS NORMALLY" if normal else "DOES NOT TRAIN NORMALLY"))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "check": check}[what](*rest))

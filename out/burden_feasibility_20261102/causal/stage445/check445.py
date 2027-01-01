"""Stage 445: a new run's settings against stage 364's run of the same seed, and its training loss. Prints names of settings only.
   python check445.py REPORT LOG STAGE_364_REPORT SEED STEPS EVERY OUT.json"""
import json
import math
import re
import sys
from pathlib import Path

report, log, old, seed, steps, every, out = sys.argv[1:]
steps, every = int(steps), int(every)
mine, other = (json.loads(Path(f).read_text()) for f in (report, old))
a, b = mine["args"], other["args"]
differ = [k for k in sorted(set(a) | set(b)) if str(a.get(k)) != str(b.get(k))]
if differ != ["bank", "out"] or str(a["seed"]) != seed or Path(a["bank"]).name != "bank_spots32x4diff" or Path(b["bank"]).name != "bank_spots32x4" or str(a["recon_only"]) == "True":
    sys.exit(f"the run differs from stage 364's in: {', '.join(differ)}")
rows = [r["step"] for r in mine["history"]]
if rows != list(range(0, steps + 1, every)):
    sys.exit("an evaluation is missing")
loss = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", Path(log).read_text(errors="replace"), re.M)}
if not {50, steps} <= loss.keys() or not all(math.isfinite(v) for v in loss.values()):
    sys.exit("a line of the training loss is missing")
Path(out).write_text(json.dumps({"seed": int(seed), "settings that differ": differ, "training_loss": {"first": loss[50], "last": loss[steps]}, "top1": [r["heldout"]["top1"]["mean"] for r in mine["history"]]}))
print(f"settings that differ from stage 364's: {', '.join(differ)}; training loss {loss[50]:.3f} at step 50, {loss[steps]:.3f} at the end")

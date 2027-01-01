"""Trial only: passes, on a throwaway copy of the trial's score.json, the gates that made-up data cannot pass (the number of
people and the three checks against real results), so that the rules' wording can be read. Usage: trial_rules.py SCORE OUT_DIR"""
import json
import sys
from pathlib import Path

import score313 as Z

d = json.loads(Path(sys.argv[1]).read_text())
d["split"]["people"] = [1121, 431]
d["split"]["check_311"]["passes"] = True
d["memory"]["check_290"] = d["check_304"] = 0.0
f = Path(sys.argv[2]) / "made_up_score.json"
f.write_text(json.dumps(d))
Z.rules(f, "sim_summary.json", sys.argv[2])

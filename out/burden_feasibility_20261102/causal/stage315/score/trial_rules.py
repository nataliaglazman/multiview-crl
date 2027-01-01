"""Trial only: passes, on a throwaway copy of the trial's score.json, the gates that made-up data cannot pass (the number of
people, stage 314's reads, stage 313's own gates), so that the rules' wording can be read. Usage: trial_rules.py SCORE SIM OUT_DIR"""
import json
import sys
from pathlib import Path

import score315 as Q

d, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[3])
d["split"]["people"] = [1121, 431]
d["check_314"] = {k: 0.0 for k in d["check_314"]}
(out / "made_up_score.json").write_text(json.dumps(d))
(out / "made_up_313.json").write_text(json.dumps({"gates": {"T (P1 trained)": True}}))
Q.rules(out / "made_up_score.json", sys.argv[2], out / "made_up_313.json", out)

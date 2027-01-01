"""Stage 326: may a whole-brain pilot run on these scans, although their gate fails for the regions (NOTES.md, 23 Dec 17:12)? Yes if they are the
same people and the same scans as planned, and the label reader finds the spot and sulcal width at .40 or more in the whole scan.

    python causal/stage326/whole_shown.py gates/s326a10/gates.json        exit 0: yes"""

import json
import sys

g = json.load(open(sys.argv[1]))
whole = g["label_reader"]["whole"]
sys.exit(0 if g["same people"] and g["same scans"] and min(whole["spot"], whole["sulcal"]) >= 0.40 else 1)

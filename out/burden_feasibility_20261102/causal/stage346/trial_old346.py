"""Trial only: adds stage 336's same-scan scores (R1, P1t) to the made-up stage336/score.json that stage 338's trial_old.py wrote. (ADNI, KIND PART ...)"""
import json
import sys
from pathlib import Path

import numpy as np
import score338 as S

adni = Path(sys.argv[1])
f = adni / "stage336/score.json"
out = json.loads(f.read_text())
for kind, part in zip(sys.argv[2::2], sys.argv[3::2]):
    with np.load(part) as d:
        keep = S.readable_old(adni, [str(x) for x in d["names"]])
        out["levels"][f"{kind} main"]["same"] = {"runs": {str(s): float(d[f"r2|main|same|{s}"][:, keep].mean()) for s in (42, 1, 2)}}
f.write_text(json.dumps(out))

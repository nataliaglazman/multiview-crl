"""Stage 336's score.json for the trial, from its own scorer's parts (ADNI, KIND PART ...)."""
import json
import sys
from pathlib import Path

import numpy as np

import score338 as S

adni, out = Path(sys.argv[1]), {"levels": {}}
for kind, part in zip(sys.argv[2::2], sys.argv[3::2]):
    with np.load(part) as d:
        keep = S.readable_old(adni, [str(x) for x in d["names"]])
        out["levels"][f"{kind} main"] = {"nomap": {"runs": {str(s): float(d[f"r2|main|nomap|{s}"][:, keep].mean()) for s in (42, 1, 2)}}}
(adni / "stage336").mkdir(exist_ok=True)
(adni / "stage336/score.json").write_text(json.dumps(out))

"""Stage 221's per-box width rule (score221.box_width, unchanged) on simulated worlds with a known number of shared
latents k, at ADNI's sizes."""
import json
import sys
import time

import numpy as np

D = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102"
sys.path[:0] = [D + "/causal/stage221", D, "/home/ng24/projects/multiview-crl"]
import score221 as S  # noqa: E402
from posthoc221_world import world  # noqa: E402

k, scale, noise = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
t0 = time.time()
tr, ho = world(k, scale, noise, 0)
out, _ = S.box_width(0, tr[0], tr[1], ho[0], ho[1])
out.update({"k": k, "scale": scale, "noise": noise, "seconds": round(time.time() - t0)})
print(json.dumps(out), flush=True)

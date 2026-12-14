"""Stage 168, E8 (added 9 Dec 12:07, before computing this; HANDOFF section 6): does a block keep its lateral edge's
position, a mixture of brain +/- lr, rather than brain and lr apart? Per block and view, crop_gate's kernel R2 of the
standardized full factors brain + lr and brain - lr, and of brain and lr alone, on the trained test exports; lower view,
median over seeds. Supports the mixture if, in the median lr-entry block, the better combination reads >= .15 above both
brain and lr alone, and the better combination's sign splits the lateral parcels into two groups.

    python mixture.py OUT_JSON [--jobs 6]
"""

import json
import sys
from pathlib import Path

import numpy as np

import evaluate as V

MARGIN = 0.15


def one(seed, c, view, target_name, z):
    meta, code = V.S6.load_blocks(V.export(seed, "trained"), z)
    lo, hi = meta["blocks"][c]
    b, l = (V.G.standardized(z[:, [V.G.NAMES.index(f)]])[:, 0] for f in ("brain", "lr"))
    target = {"brain": b, "lr": l, "plus": b + l, "minus": b - l}[target_name]
    return seed, c, view, target_name, V.G.kernel_r2(code[view][:, lo:hi], target)


def run(out, jobs=6):
    from joblib import Parallel, delayed

    import factor_map as F

    z = F.factors("test")
    parcels = sorted({c for c, f in V.entries() if f == "lr"})
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(one)(s, c, v, t, z) for s in V.SEEDS for c in parcels for v in V.VIEWS
        for t in ("brain", "lr", "plus", "minus"))
    reads = {}
    for s, c, v, t, r in rows:
        reads.setdefault(c, {}).setdefault(t, {}).setdefault(v, []).append(r)
    res = {"parcels": {}}
    for c in parcels:
        med = {t: min(float(np.median(reads[c][t][v])) for v in V.VIEWS) for t in ("brain", "lr", "plus", "minus")}
        best = "plus" if med["plus"] >= med["minus"] else "minus"
        med["best"], med["gain"] = best, med[best] - max(med["brain"], med["lr"])
        res["parcels"][c] = med
    gains = [res["parcels"][c]["gain"] for c in parcels]
    sides = {t: [c for c in parcels if res["parcels"][c]["best"] == t] for t in ("plus", "minus")}
    res["median_gain"] = float(np.median(gains))
    res["sides"] = sides
    res["verdict"] = "supports" if res["median_gain"] >= MARGIN and all(sides.values()) else "does not support"
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print("parcel  brain    lr  brain+lr  brain-lr  better  gain over both")
    for c in parcels:
        m = res["parcels"][c]
        print(f"{c:6s} {m['brain']:6.2f} {m['lr']:5.2f} {m['plus']:9.2f} {m['minus']:9.2f}  {m['best']:6s} {m['gain']:+.2f}")
    print(f"E8: median gain {res['median_gain']:+.2f}; plus side {sides['plus']}; minus side {sides['minus']}: "
          f"{res['verdict']}")
    return res


if __name__ == "__main__":
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 6
    run(sys.argv[1], jobs)

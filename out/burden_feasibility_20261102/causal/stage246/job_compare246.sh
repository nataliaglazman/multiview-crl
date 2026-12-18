#!/bin/bash
# Stage 246, the early read's check (NOTES.md, early read, 17 Dec about 16:35): after training, each seed's step-20,000
# export and extra codes, made again by job_train246.sh at the end (on the V100), against the frozen copies the early
# job made (exports_20k_early/, extra_codes_early/; on a CPU). Every array is compared: the same keys and shapes, text
# and integer arrays equal, numbers within 1e-4 (largest absolute difference). The early read stands only if every file
# of every exported seed passes; otherwise it is withdrawn and the final exports are scored in its place. Aggregates
# only (no subject ID is printed): adni/stage246/compare_early.json. A CPU job, not on h1-h3:
#   bash out/burden_feasibility_20261102/stage246/job_compare246.sh
# The job always exits 0; its last line says DONE or FAILED.
set -uo pipefail
cd "$(dirname "$0")/../../.."
O=out/burden_feasibility_20261102/adni/stage246
finish() { echo "$(date '+%F %T') stage 246 compare $1"; exit 0; }
export OMP_NUM_THREADS=8 PYTHONWARNINGS=ignore
echo "$(date '+%F %T') stage 246 compare on $(hostname)"
python - "$O" <<'PYEOF' || finish "FAILED: the comparison did not run"
import json, sys
from pathlib import Path
import numpy as np

O = Path(sys.argv[1])
TOL = 1e-4
out = {"tolerance": TOL, "seeds": {}}
stands = True
for seed in (42, 1, 2):
    b = f"adni_n4_96_codebatch_predict1_c20_50k_j3_amigo_s{seed}_step20k.npz"
    cv = f"adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s{seed}.npz"
    pairs = {"export": (O / "exports_20k" / b, O / "exports_20k_early" / b),
             "extra_B": (O / "extra_codes" / b, O / "extra_codes_early" / b),
             "extra_CV": (O / "extra_codes" / cv, O / "extra_codes_early" / cv)}
    done = (O / f"DONE_B_s{seed}").exists()
    seed_out = {"done": done}
    for name, (final, early) in pairs.items():
        r = {"final": final.exists(), "early": early.exists()}
        if not (done and r["final"] and r["early"]):
            r["pass"] = None if not done else False
            seed_out[name] = r
            if done:
                stands = False
            continue
        r["final_newer"] = final.stat().st_mtime > early.stat().st_mtime
        f, e = np.load(final, allow_pickle=True), np.load(early, allow_pickle=True)
        r["keys_equal"] = sorted(f.files) == sorted(e.files)
        worst, scale, exact = 0.0, 0.0, True
        for k in set(f.files) & set(e.files):
            x, y = f[k], e[k]
            if x.shape != y.shape:
                exact = False
                continue
            if x.dtype.kind in "fc" and y.dtype.kind in "fc":
                if x.size:
                    if not (np.isfinite(x).all() and np.isfinite(y).all()):
                        exact = False
                    worst = max(worst, float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))))
                    scale = max(scale, float(np.nanmax(np.abs(y))))
            elif not np.array_equal(x, y):
                exact = False
        r.update({"max_abs_diff": worst, "max_abs_value": scale, "other_arrays_equal": exact})
        r["pass"] = bool(r["final_newer"] and r["keys_equal"] and exact and worst <= TOL)
        stands = stands and r["pass"]
        seed_out[name] = r
    out["seeds"][f"s{seed}"] = seed_out
done_n = sum(v["done"] for v in out["seeds"].values())
out["seeds_done"] = done_n
unchecked = [s for s, v in out["seeds"].items() if not v["done"]]
out["unchecked_seeds"] = unchecked
out["early_read"] = "withdrawn" if not stands else "stands" if not unchecked else "stands where checked"
out["early_read_stands"] = out["early_read"] == "stands"
(O / "compare_early.json").write_text(json.dumps(out, indent=1))
for s, v in out["seeds"].items():
    for name in ("export", "extra_B", "extra_CV"):
        r = v.get(name, {})
        print(s, name, "pass" if r.get("pass") else f"FAIL {r}" if r.get("pass") is False else "not done",
              f"max |diff| {r.get('max_abs_diff', float('nan')):.2e} (largest |value| {r.get('max_abs_value', float('nan')):.2f})")
print("EARLY READ", {"stands": "STANDS", "withdrawn": "WITHDRAWN (the final exports are scored in its place)",
                     "stands where checked": f"STANDS WHERE CHECKED (unchecked: {unchecked})"}[out["early_read"]])
PYEOF
[ -s "$O/compare_early.json" ] || finish "FAILED: no compare_early.json"
finish DONE

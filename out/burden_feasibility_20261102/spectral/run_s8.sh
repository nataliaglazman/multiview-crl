#!/bin/bash
# Check S8 (rules in HANDOFF section 5, written before any S8 run): waits for S7 to finish, then runs, in S6's setting
# (burden read at .15 in T1, 3 style inputs, batch 32): at s = .4 and .2, the partial and residual arms at width 10 and
# ordinary batches at width 13; at s = .2 also code and mixed batches at width 10. Earlier runs of identical settings
# (S6 ordinary at width 10; S7 code and mixed at s = .4) are copied in. Then reads both rules into s8_report.txt.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while pgrep -f '[r]un_s7.sh|[b]ank_like_sim.py grid s7|[s]pectral_sim.py grid s7b' > /dev/null; do sleep 30; done
echo "$(date +%H:%M) S7 finished; S8 starts"
mkdir -p s8/scale0.4_batch32 s8/scale0.2_batch32
cp -n s6/scale0.4_batch32/ordinary_w10_s*.json s7/scale0.4_batch32/code_w10_s*.json \
    s7/scale0.4_batch32/mixed_w10_s*.json s8/scale0.4_batch32/
cp -n s6/scale0.2_batch32/ordinary_w10_s*.json s8/scale0.2_batch32/
G="nice -n 10 $PY bank_like_sim.py grid"
F="--faint-t1 0.15 --jobs 3 --threads 2"
$G s8/scale0.4_batch32 --conditions 0.4:32 --arms partial residual --widths 10 $F
$G s8/scale0.4_batch32 --conditions 0.4:32 --arms ordinary --widths 13 $F
$G s8 --conditions 0.2:32 --arms partial residual code mixed --widths 10 $F
$G s8 --conditions 0.2:32 --arms ordinary --widths 13 $F
echo "$(date +%H:%M) S8 grids done"
"$PY" - << 'EOF' > s8_report.txt
import json, glob
import numpy as np

names = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
print("== Check S8: fixes from causal inference, in S6's setting (no faintness, batch 32); complete = all 7 own parts'")
print("   kernel R2 >= .7 of the readings' ceiling in both views (6 seeds per cell)")
counts = {}
for scale in (0.4, 0.2):
    rows = [json.load(open(f)) for f in glob.glob(f"s8/scale{scale}_batch32/*.json")]
    print(f"\n   coupling s = {scale}")
    for arm, w in (("ordinary", 10), ("ordinary", 13), ("code", 10), ("mixed", 10), ("partial", 10), ("residual", 10)):
        sel = [r for r in rows if r["arm"] == arm and r["width"] == w]
        if not sel:
            continue
        counts[(scale, arm, w)] = sum(r["complete"] for r in sel)
        ratio = np.mean([[min(r["kernel_r2_code"][v][j] / max(r["kernel_r2_ceiling"][v][j], 1e-6) for v in range(2))
                          for j in range(7)] for r in sel], 0)
        label = f"{arm} w{w}" + (" + 3 residual units" if arm == "residual" else "")
        print(f"   {label:30s} complete {counts[(scale, arm, w)]}/{len(sel)}, hold {sum(r['holds'] for r in sel)}/{len(sel)} | "
              + " ".join(f"{n[:5]} {x:.2f}" for n, x in zip(names, ratio)))


def verdict(new, base, gain):
    diffs = [counts.get((s, *new), 0) - counts.get((s, *base), 0) for s in (0.4, 0.2)]
    if max(diffs) >= gain and min(diffs) >= 0:
        return "works", diffs
    if max(diffs) <= 0:
        return "fails", diffs
    return "unresolved", diffs


v, d = verdict(("partial", 10), ("mixed", 10), 2)
print(f"\nS8a, conditioning on the dominant content (partial minus mixed, s .4 / .2: {d}): {v}")
v, d = verdict(("residual", 10), ("ordinary", 13), 3)
print(f"S8b, the residual term (residual minus ordinary at width 13, s .4 / .2: {d}): {v}")
EOF
cat s8_report.txt
echo "$(date +%H:%M) S8 done"

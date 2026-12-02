#!/bin/bash
# Check S7 (rules in HANDOFF section 5, written before any S7 run): waits for S6's grid to finish, then
#   S7a: bank_like_sim at S6's setting (scale .4, burden read at .15 in T1, batch 32), code and mixed batches, widths 8
#        and 10, seeds 0-5, beside S6's ordinary-batch runs of the same setting (copied in);
#   S7b: spectral_sim on S4's failing case (regime A, a .1, 4 style inputs) with mixed batches, widths 5 and 8;
# then reads both by their rules into s7_report.txt.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while pgrep -f '[b]ank_like_sim.py (grid|report6) s6' > /dev/null; do sleep 30; done
echo "$(date +%H:%M) S6 finished; S7 starts"
mkdir -p s7/scale0.4_batch32
cp -n s6/scale0.4_batch32/ordinary_w8_s*.json s6/scale0.4_batch32/ordinary_w10_s*.json s7/scale0.4_batch32/
nice -n 10 "$PY" bank_like_sim.py grid s7/scale0.4_batch32 --faint-t1 0.15 --conditions 0.4:32 --arms code mixed \
    --widths 8 10 --jobs 3 --threads 2 &
nice -n 10 "$PY" spectral_sim.py grid s7b --regimes A --widths 5 8 --seeds 0 1 2 3 4 5 --steps 20000 --train-size 2000 \
    --batch 32 --faint 0.1 --style 4 --mixed-batches --jobs 2 --threads 2
wait
echo "$(date +%H:%M) S7 grids done"
"$PY" - << 'EOF' > s7_report.txt
import json, glob
import numpy as np

rows = [json.load(open(f)) for f in glob.glob("s7/scale0.4_batch32/*.json")]
print("== Check S7a: the bank-like setting at the bank's coupling (scale .4, no faintness, batch 32)")
print("   complete = all 7 own parts' kernel R2 >= .7 of the readings' ceiling in both views; hold = the bank's rule")
count = {}
for arm in ("ordinary", "code", "mixed"):
    cells = []
    for w in (8, 10):
        sel = [r for r in rows if r["arm"] == arm and r["width"] == w]
        count[(arm, w)] = sum(r["complete"] for r in sel)
        cells.append(f"w{w} complete {count[(arm, w)]}/{len(sel)}, hold {sum(r['holds'] for r in sel)}/{len(sel)}")
    print(f"   {arm:9s} " + " | ".join(cells))
names = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
for arm in ("ordinary", "code", "mixed"):
    sel = [r for r in rows if r["arm"] == arm and r["width"] == 10]
    if sel:
        ratio = np.mean([[min(r["kernel_r2_code"][v][j] / max(r["kernel_r2_ceiling"][v][j], 1e-6) for v in range(2))
                          for j in range(7)] for r in sel], 0)
        print(f"   {arm:9s} w10 code/ceiling: " + " ".join(f"{n[:5]} {x:.2f}" for n, x in zip(names, ratio)))
ordinary, code, mixed = count[("ordinary", 10)], count[("code", 10)], count[("mixed", 10)]
if ordinary > 2:
    s7a = f"not testable (ordinary batches already complete in {ordinary} of 6)"
else:
    best = max(ordinary, code)
    s7a = "works" if mixed >= 4 and mixed >= best + 3 else "fails" if mixed <= best else "unresolved"
print(f"\nS7a (width 10: mixed {mixed}, code {code}, ordinary {ordinary} of 6): {s7a}")

rows = [json.load(open(f)) for f in glob.glob("s7b/a0.1_style4/*.json")]
print("\n== Check S7b: S4's failing case (regime A, a .1, 4 style inputs) with mixed batches; complete = every factor's")
print("   kernel R2 >= .5 in both views (ordinary and code batches: 0 of 6 at both widths)")
done = {}
for w in (5, 8):
    sel = [r for r in rows if r["width"] == w]
    done[w] = sum(r["complete"] for r in sel)
    f4 = np.mean([min(v["kernel_r2"][3] for v in r["views"]) for r in sel])
    low = np.mean([min(min(v["kernel_r2"][i] for v in r["views"]) for i in range(3)) for r in sel])
    print(f"   width {w}: {done[w]} of {len(sel)} complete; factor 4's R2 {f4:.2f}; factors 1-3's lowest {low:.2f}")
best = max(done.values())
print(f"\nS7b (complete in at least 4 of 6 at width 5 or 8): {'works' if best >= 4 else 'fails' if best <= 1 else 'unresolved'}")
EOF
cat s7_report.txt
echo "$(date +%H:%M) S7 done"

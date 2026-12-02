#!/bin/bash
# Check S9 (rules in HANDOFF section 5, written before its runs): waits for S8, then S4's failing case (regime A, a .1,
# 4 style inputs) with partial batches at widths 5 and 8, seeds 0-5, and reads the rule into s9_report.txt.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/monai_env/bin/python}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
while pgrep -f '[r]un_s8.sh|[b]ank_like_sim.py grid s8' > /dev/null; do sleep 30; done
echo "$(date +%H:%M) S8 finished; S9 starts"
nice -n 10 "$PY" spectral_sim.py grid s9 --regimes A --widths 5 8 --seeds 0 1 2 3 4 5 --steps 20000 --train-size 2000 \
    --batch 32 --faint 0.1 --style 4 --partial-batches --jobs 3 --threads 2
"$PY" - << 'PYEOF' > s9_report.txt
import json, glob
import numpy as np
rows = [json.load(open(f)) for f in glob.glob("s9/a0.1_style4/*.json")]
print("== Check S9: S4's failing case (regime A, a .1, 4 style inputs) with partial batches; complete = every factor's")
print("   kernel R2 >= .5 in both views (ordinary, code and mixed batches: 0 of 6 at both widths)")
done = {}
for w in (5, 8):
    sel = [r for r in rows if r["width"] == w]
    done[w] = sum(r["complete"] for r in sel)
    f4 = np.mean([min(v["kernel_r2"][3] for v in r["views"]) for r in sel])
    low = np.mean([min(min(v["kernel_r2"][i] for v in r["views"]) for i in range(3)) for r in sel])
    print(f"   width {w}: {done[w]} of {len(sel)} complete; factor 4's R2 {f4:.2f}; factors 1-3's lowest {low:.2f}")
best, worst = max(done.values()), max(done.values())
print(f"\nS9 (complete in at least 4 of 6 at width 5 or 8): {'works' if best >= 4 else 'fails' if best <= 1 else 'unresolved'}")
PYEOF
cat s9_report.txt
echo "$(date +%H:%M) S9 done"

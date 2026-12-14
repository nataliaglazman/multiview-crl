#!/bin/bash
# MCC and DCI beside the paper's completeness rule (no training; runs/ and other stages' files are only read).
#   1. twins: each code's untrained twin on the CPU (twins.py = causal_bundle.py --untrained; --train adds the
#      twin's training-subject codes for the 10-unit parents, whose top-7 shared directions are the charts' floor);
#   2. reproduction check: twins.py's twins of the PC runs against their existing causal_bundle.py --untrained floors;
#   3. parity check: score.py's D and C against eval.protocol.run_dci_compare._score_dci on one code;
#   4. score: every representation and its floor, both views, two target sets, into mcc_dci.json, the two CSVs and
#      table.txt.
# Usage, from anywhere: bash out/burden_feasibility_20261102/causal/metrics_mcc_dci/run.sh [twins|check|score|all]
# One job at a time on the PC, nice -n 10. Torch forward passes use 8 threads; the scoring forks a joblib pool, so
# its BLAS/OpenMP threads are 1 each.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/metrics_mcc_dci
PY=${PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
R=$D/runs
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_
PL=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. CUDA_VISIBLE_DEVICES=""
step=${1:-all}

if [ "$step" = twins ] || [ "$step" = all ]; then
    echo "$(date +%H:%M) 1. twins"
    wide=("$R/${P}c10_20k")
    for s in 2 3 4 5; do wide+=("$R/${P}c10_20k_s$s"); done
    for s in 36 37 38 39 40 66 67 68 69 70 71 72 73 74 75; do wide+=("$R/${P}c10_20k_a100_s$s"); done
    narrow=()
    for s in 6 7 8 9 10 11 12 13 14 15; do narrow+=("$R/${P}c8_20k_a100_s$s" "$R/${PL}c8_20k_a100_s$s"); done
    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" "$S/twins.py" "$S/floors" "${wide[@]}" --train
    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 nice -n 10 "$PY" "$S/twins.py" "$S/floors" "${narrow[@]}"
fi

if [ "$step" = check ] || [ "$step" = all ]; then
    echo "$(date +%H:%M) 2. twins.py against the existing causal_bundle.py --untrained floors"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" - "$D/causal" "$S/floors" <<'EOF' | tee "$S/check_twins.txt"
import sys
from pathlib import Path
import numpy as np
old_dir, new_dir = map(Path, sys.argv[1:])
worst = 0.0
for new in sorted(new_dir.glob("*.floor.npz")):
    old = old_dir / new.name
    if not old.exists():
        continue
    a, b = np.load(old), np.load(new)
    for k in ("z_content", "z_own", "emb_view1", "emb_view2"):
        diff = float(np.abs(a[k] - b[k]).max())
        scale = float(np.abs(a[k]).max())
        worst = max(worst, diff / scale)
        print(f"{new.name[-40:]:40s} {k:10s} max |diff| {diff:.2e} (scale {scale:.2e})")
print(f"worst relative difference {worst:.2e}: {'same twin' if worst < 1e-3 else 'DIFFERENT TWIN'}")
EOF
    # twins of one seed share an architecture and init across the recipe (76 B) and plain (110) runs
    OMP_NUM_THREADS=1 "$PY" - "$S/floors" <<'EOF' | tee -a "$S/check_twins.txt"
import sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1])
P = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_"
for s in range(6, 16):
    a = np.load(d / f"{P}codebatch_predict1_c8_20k_a100_s{s}.floor.npz")
    b = np.load(d / f"{P}plain_c8_20k_a100_s{s}.floor.npz")
    same = all(np.array_equal(a[k], b[k]) for k in ("emb_view1", "emb_view2"))
    print(f"s{s}: recipe and plain twins {'identical' if same else 'differ'}")
EOF
    echo "$(date +%H:%M) 3. parity of D and C with run_dci_compare._score_dci"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 "$PY" "$S/score.py" "$S" --check \
        | tee "$S/check_parity.txt"
fi

if [ "$step" = score ] || [ "$step" = all ]; then
    echo "$(date +%H:%M) 4. score"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 "$PY" "$S/score.py" "$S" --jobs "${JOBS:-12}" \
        2>&1 | tee "$S/score.log"
fi
echo "$(date +%H:%M) done ($step)"

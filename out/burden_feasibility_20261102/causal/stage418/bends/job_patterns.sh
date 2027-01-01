#!/bin/bash
# Processor job, group averages only. Always exits 0.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; H=$D/stage418bends; O=$D/adni/stage418bends
(cd $H && sha256sum -c --quiet frozen_patterns.sha256) || { echo "JOB FAILED: a frozen file changed"; exit 0; }
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export PYTHONPATH=$H:$D:out/regional_pilot_20261028/shim:.:$D/adni/stage115/vendor
echo "$(date '+%F %T') START patterns"
python $H/patterns_adni.py $D/stage301 $D/adni/bank_n4_96 $D/adni/bank_n4_192 > $O/patterns_adni.txt 2>&1 || { echo "JOB FAILED: $(tail -n 1 $O/patterns_adni.txt | cut -c1-300)"; exit 0; }
echo "$(date '+%F %T') JOB DONE"

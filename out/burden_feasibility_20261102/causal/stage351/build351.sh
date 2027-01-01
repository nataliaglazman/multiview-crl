#!/bin/bash
# Stage 351: rebuild stage 283's bank H in a new folder, as gates283.sh built it (gain 1.0, radius 0.09, 6 workers,
# one thread each), remake its residual channel, and compare with the saved records. Trains nothing.
set -uo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102; S=$D/causal/stage351; B=bank_causal_nofield_fixedpos_s283h_s351
PY=$HOME/miniconda3/envs/monai_env/bin/python
echo 600 > /proc/self/oom_score_adj
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ -e $D/$B ] && { echo "$B exists"; exit 1; }
echo "$(date '+%F %T') build"
$PY $D/causal/stage283/build283.py $D/$B --gain 1.0 --radius 0.09 --workers 6 > $S/gates/build.log 2>&1
grep -qx 'BANK DONE' $S/gates/build.log || { echo "FAILED: build"; exit 1; }
echo "$(date '+%F %T') residual"
(cd $D && BANK_WORKERS=6 $PY residual_bank.py $B t1_04 flair) > $S/gates/residual.log 2>&1
grep -qx 'RESIDUAL DONE' $S/gates/residual.log || { echo "FAILED: residual"; exit 1; }
echo "$(date '+%F %T') compare"
$PY $S/check351.py > $S/gates/bank_check.txt 2>&1
tail -1 $S/gates/bank_check.txt
echo "$(date '+%F %T') BUILD SCRIPT ENDED"

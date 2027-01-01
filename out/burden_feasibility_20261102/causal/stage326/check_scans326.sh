#!/bin/bash
# Stage 326: after build326.py: links the bank TAG into the stage root, reads every region with the label reader (GPU), runs the
# gate on the scans, and only if it passes cuts out and copies the 16 regions.   bash causal/stage326/check_scans326.sh s326a40
#   bash causal/stage326/check_scans326.sh s326a20 scans      stops after the gate (the regions are cut only when a pilot allows the test)
set -euo pipefail
cd /home/ng24/projects/multiview-crl
TAG=${1:?usage: check_scans326.sh TAG [scans]}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
B=bank_causal_nofield_fixedpos_$TAG
PY=$HOME/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo 850 > /proc/self/oom_score_adj
until grep -q "^BANK DONE" $S/logs/build_${TAG#s326}.log; do
    grep -qE "^Traceback|Error" $S/logs/build_${TAG#s326}.log && { echo "the build failed"; exit 1; }
    sleep 5
done
[ -e $D/$B ] || ln -s /data/natalia/synthetic_banks/stage326/$B $D/$B
mkdir -p $S/gates/$TAG
echo "$(date '+%F %T') built; the label reader"
"$PY" $S/size326.py $S/gates/$TAG/size.json $D/$B > $S/gates/$TAG/size.txt
echo "$(date '+%F %T') the gate"
"$PY" $S/gates326.py $TAG
if [ "${2:-}" = scans ]; then echo "$(date '+%F %T') SCANS CHECKED (no regions cut)"; exit 0; fi
echo "$(date '+%F %T') the regions"
bash -c "$(cat $S/banks326.sh)" banks326.sh $TAG > $S/logs/banks_$TAG.log 2>&1 || { tail -n 3 $S/logs/banks_$TAG.log; exit 1; }
tail -n 1 $S/logs/banks_$TAG.log

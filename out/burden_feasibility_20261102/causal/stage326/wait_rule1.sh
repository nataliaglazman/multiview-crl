#!/bin/bash
# Stage 326: waits for the last ten whole-brain runs of 11 units (seeds 11-15, both kinds of batches; long326.sh, PID in $1), then reads
# rule 1 (rule1_326.py). It starts nothing else and stops nothing. Writes run/rule1_s326a40.txt and logs/rule1_s326a40.log.
#   bash causal/stage326/wait_rule1.sh PID
set -uo pipefail
cd /home/ng24/projects/multiview-crl || exit 1
pid=${1:?usage: wait_rule1.sh PID}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s326a40
ready() {
    local nb s n
    for nb in "" _nb1999; do for s in 11 12 13 14 15; do
        n=${P}${nb}_codebatch_predict0_c11_50k_s$s
        [ -s $S/bundles/$n.s50000.npz ] && [ -s $S/bundles/$n.floor.npz ] && /usr/bin/grep -qax DONE $D/logs/$n.log || return 1
    done; done
}
until ready; do
    kill -0 "$pid" 2> /dev/null || { sleep 60; ready && break; echo "$(date '+%F %T') the training process $pid has ended and runs are missing"; exit 1; }
    sleep 60
done
echo "$(date '+%F %T') all twenty runs are there"
export PYTHONPATH=$PWD/$D:$PWD/out/regional_pilot_20261028/shim:$PWD PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$HOME/miniconda3/envs/monai_env/bin/python" $S/rule1_326.py s326a40 > $S/logs/rule1_s326a40.log 2>&1 || { echo "$(date '+%F %T') THE READ FAILED"; tail -n 5 $S/logs/rule1_s326a40.log; exit 1; }
echo "$(date '+%F %T') RULE 1 READ"
cut -c1-250 $S/run/rule1_s326a40.txt

#!/bin/bash
# Stage 326: waits for the whole-brain runs of 128 units (seeds 6-10; long326.sh, its PID in $1) and reads them (rule3_326.py). It starts
# nothing else and stops nothing.
#   bash causal/stage326/wait_rule3.sh PID alike FOLDER    the five with look-alike batches: a first look, no rule, written to FOLDER
#   bash causal/stage326/wait_rule3.sh PID all             all ten: rule 3's word -> run/rule3_s326a40.txt, logs/rule3_s326a40.log
set -uo pipefail
cd /home/ng24/projects/multiview-crl || exit 1
pid=${1:?usage: wait_rule3.sh PID alike FOLDER, or PID all}
D=out/burden_feasibility_20261102
S=$D/causal/stage326
P=ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s326a40
case ${2:-} in
    alike) kinds=("") args=(alike "${3:?name a scratch folder}") log=$3/log.txt out=$3/rule3_s326a40_part.txt; mkdir -p "$3" ;;
    all) kinds=("" _nb1999) args=() log=$S/logs/rule3_s326a40.log out=$S/run/rule3_s326a40.txt ;;
    *) echo "say alike or all"; exit 1 ;;
esac
ready() {
    local nb s n
    for nb in "${kinds[@]}"; do for s in 6 7 8 9 10; do
        n=${P}${nb}_codebatch_predict0_c128_50k_s$s
        [ -s $S/bundles/$n.s50000.npz ] && [ -s $S/bundles/$n.floor.npz ] && /usr/bin/grep -qax DONE $D/logs/$n.log || return 1
    done; done
}
until ready; do
    kill -0 "$pid" 2> /dev/null || { sleep 60; ready && break; echo "$(date '+%F %T') the training process $pid has ended and runs are missing"; exit 1; }
    sleep 60
done
echo "$(date '+%F %T') the 128-unit runs are there ($2)"
export PYTHONPATH=$PWD/$D:$PWD/out/regional_pilot_20261028/shim:$PWD PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$HOME/miniconda3/envs/monai_env/bin/python" $S/rule3_326.py s326a40 "${args[@]}" > "$log" 2>&1 || { echo "$(date '+%F %T') THE READ FAILED"; tail -n 5 "$log"; exit 1; }
echo "$(date '+%F %T') READ ($2)"
cut -c1-300 "$out"

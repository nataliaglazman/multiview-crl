#!/bin/bash
# Stage 275's watcher on the PC (rules in NOTES.md): polls CREATE every 10 minutes until all five runs' logs end in
# DONE (a log with a Traceback, or a job gone from the queue without DONE, stops it), copies the runs and logs back,
# then the PC part, one step at a time: exports (trained and untrained), block reads, stage 271's heads on the new
# codes, and the rules text (run/rules.txt). Run detached; its PID goes to wait.pid.
#   nohup bash causal/stage275/wait.sh JOBID > causal/stage275/logs/wait.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../../.."   # repo root
D=out/burden_feasibility_20261102
S=$D/causal/stage275
JOB=$1
echo $$ > $S/wait.pid
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl/$D
P=ssl_geo16pb_untied_nores_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
SEEDS="166 167 168 169 170"
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60 -o ControlPath="$CM" create "$1" 2> /dev/null; }
while true; do
    done_n=0; bad=""
    for s in $SEEDS; do
        last=$(dst "tail -1 $T/logs/${P}_s$s.log 2> /dev/null")
        [ "$last" = DONE ] && done_n=$((done_n + 1))
        dst "grep -q Traceback $T/logs/${P}_s$s.log 2> /dev/null" && bad="$bad s$s"
    done
    queued=$(dst "squeue -h -j $JOB -o %i 2> /dev/null | wc -l")
    echo "$(date '+%F %T') done $done_n of 5; jobs still queued or running: ${queued:-?}${bad:+; tracebacks:$bad}"
    [ $done_n -eq 5 ] && break
    if [ -n "$bad" ] || { [ "${queued:-1}" = 0 ] && [ $done_n -lt 5 ]; }; then
        echo "$(date '+%F %T') STOPPED: a run failed or the jobs ended unfinished"; exit 1
    fi
    sleep 600
done
echo "$(date '+%F %T') copying back"
for s in $SEEDS; do
    dst "cd $T && tar cf - runs/${P}_s$s logs/${P}_s$s.log logs/stage275_${s}_$JOB.out" | tar xf - -C $D \
        || { echo "FAILED: copy of s$s"; exit 1; }
done
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
OMP_NUM_THREADS=4 $PY $S/export275.py $S/inputs || exit 1
OMP_NUM_THREADS=4 $PY $S/export275.py $S/inputs --untrained || exit 1
mkdir -p $S/run
OMP_NUM_THREADS=1 $PY $S/reads275.py $S/inputs $S/run/code_reads.json --jobs 12 || exit 1
OMP_NUM_THREADS=1 $PY $S/reads275.py $S/inputs $S/run/code_reads_untrained.json --tag untrained_ --jobs 12 || exit 1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $S/score275.py heads $S/inputs $S/run/code_reads.json \
    $S/run/heads --jobs 12 --device cuda || exit 1
OMP_NUM_THREADS=4 $PY $S/score275.py rules $S/run/code_reads.json $S/run/heads --summary $S/run/rules.txt || exit 1
echo "$(date '+%F %T') STAGE 275 DONE"

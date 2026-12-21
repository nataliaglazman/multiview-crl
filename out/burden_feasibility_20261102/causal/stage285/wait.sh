#!/bin/bash
# Stage 285's watcher on the PC (rules in NOTES.md): stage 275's watcher with this stage's names. Polls CREATE every 10
# minutes until all five runs' logs end in DONE (a log with a Traceback, or a job gone from the queue without DONE,
# stops it), copies the runs and logs back, then the PC part, one step at a time: exports (trained and untrained, stage
# 275's export275.py), block reads (reads275.py), stage 271's heads (score275.py heads), and this stage's rules text
# (score285.py, run/rules.txt). Run detached; its PID goes to wait.pid.
#   nohup bash causal/stage285/wait.sh JOBID > causal/stage285/logs/wait.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../../.."   # repo root
D=out/burden_feasibility_20261102
S=$D/causal/stage285
S5=$D/causal/stage275
JOB=$1
echo $$ > $S/wait.pid
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl/$D
P=ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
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
    dst "cd $T && tar cf - runs/${P}_s$s logs/${P}_s$s.log logs/stage285_${s}_$JOB.out" | tar xf - -C $D \
        || { echo "FAILED: copy of s$s"; exit 1; }
done
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
OMP_NUM_THREADS=4 $PY $S5/export275.py $S/inputs --runs-dir $D/runs --prefix $P || exit 1
OMP_NUM_THREADS=4 $PY $S5/export275.py $S/inputs --runs-dir $D/runs --prefix $P --untrained || exit 1
mkdir -p $S/run
OMP_NUM_THREADS=1 $PY $S5/reads275.py $S/inputs $S/run/code_reads.json --jobs 12 || exit 1
OMP_NUM_THREADS=1 $PY $S5/reads275.py $S/inputs $S/run/code_reads_untrained.json --tag untrained_ --jobs 12 || exit 1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $S5/score275.py heads $S/inputs $S/run/code_reads.json \
    $S/run/heads --jobs 12 --device cuda || exit 1
OMP_NUM_THREADS=4 $PY $S/score285.py rules $S/run/code_reads.json $S/run/heads --logs $D/logs \
    --summary $S/run/rules.txt || exit 1
echo "$(date '+%F %T') STAGE 285 DONE"

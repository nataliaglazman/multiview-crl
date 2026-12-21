#!/bin/bash
# Stage 285's second watcher (rules in NOTES.md), started by runai/submit285.sh from memory in place of wait.sh once
# some seeds moved from CREATE's queue to Run:ai (21 Dec, at the user's request). wait.sh's steps with two sources:
# polls CREATE (job JOBID) for the seeds left there and Run:ai for the moved seeds every 10 minutes until every run's
# log ends in DONE. A CREATE log with a Traceback, or CREATE's jobs gone with a CREATE seed unfinished, stops it, as in
# wait.sh; a Run:ai job restarts itself, so its restarts and tracebacks are reported, not stopped on. Then copies the
# runs and logs back from both, runs wait.sh's PC part unchanged (exports, block reads, stage 271's heads, this stage's
# rules text into run/rules.txt), and adds R285 to stage 286 (run286.sh score; stage 286's NOTES, "Run").
#   bash causal/stage285/wait2.sh JOBID "MOVED SEEDS"      (e.g. 39443507 "168 169 170")
set -uo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
S=$D/causal/stage285
S5=$D/causal/stage275
JOB=$1
MOVED=$2
echo $$ > $S/wait.pid
CM=/run/user/$(id -u)/cm-create
T=/scratch/users/k24058220/crl-2/multiview-crl/$D
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_geo16pb_untied_nores_nb1999_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
SEEDS="166 167 168 169 170"
LEFT=$(for s in $SEEDS; do case " $MOVED " in *" $s "*) ;; *) printf '%s ' $s ;; esac; done)
dst() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=60 -o ControlPath="$CM" create "$1" 2> /dev/null; }
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 aicheadnode "$1" 2> /dev/null; }
echo "$(date '+%F %T') seeds on CREATE (job $JOB): $LEFT; seeds on Run:ai: $MOVED"
while true; do
    done_n=0; bad=""; runai_bad=""
    for s in $LEFT; do
        last=$(dst "tail -1 $T/logs/${P}_s$s.log 2> /dev/null")
        [ "$last" = DONE ] && done_n=$((done_n + 1))
        dst "grep -q Traceback $T/logs/${P}_s$s.log 2> /dev/null" && bad="$bad s$s"
    done
    for s in $MOVED; do
        last=$(remote "tail -1 $R/logs/${P}_s$s.log 2> /dev/null | tr -d '\000'")
        [ "$last" = DONE ] && done_n=$((done_n + 1))
        remote "grep -q Traceback $R/logs/${P}_s$s.log 2> /dev/null" && runai_bad="$runai_bad s$s"
    done
    queued=$(dst "squeue -h -j $JOB -o %i 2> /dev/null | wc -l")
    restarts=$(remote "ls $R/stage285/preempted 2> /dev/null | wc -l")
    jobs=$(remote "runai training standard list --project nglazman 2>&1" | awk '/burden-s285-/ {print $1 "=" $4}' | tr '\n' ' ')
    echo "$(date '+%F %T') done $done_n of 5; CREATE jobs queued or running: ${queued:-?}${bad:+; CREATE tracebacks:$bad}; Run:ai: ${jobs:-none listed}, restarts ${restarts:-?}${runai_bad:+, tracebacks in current logs:$runai_bad}"
    [ $done_n -eq 5 ] && break
    left_done=0
    for s in $LEFT; do [ "$(dst "tail -1 $T/logs/${P}_s$s.log 2> /dev/null")" = DONE ] && left_done=$((left_done + 1)); done
    if [ -n "$bad" ] || { [ "${queued:-1}" = 0 ] && [ $left_done -lt $(wc -w <<< "$LEFT") ]; }; then
        echo "$(date '+%F %T') STOPPED: a CREATE run failed or CREATE's jobs ended unfinished"; exit 1
    fi
    sleep 600
done
echo "$(date '+%F %T') copying back"
for s in $LEFT; do
    dst "cd $T && tar cf - runs/${P}_s$s logs/${P}_s$s.log logs/stage285_${s}_$JOB.out" | tar xf - -C $D \
        || { echo "FAILED: copy of s$s from CREATE"; exit 1; }
done
for s in $MOVED; do
    n=${P}_s$s
    if [ -e $D/runs/$n ] || [ -e $D/logs/$n.log ]; then echo "FAILED: $n already exists on the PC"; exit 1; fi
    scp -q -r -o BatchMode=yes "aicheadnode:$R/runs/$n" "$D/runs/$n" && scp -q -o BatchMode=yes "aicheadnode:$R/logs/$n.log" "$D/logs/$n.log" \
        && scp -q -o BatchMode=yes "aicheadnode:$R/stage285/logs/job_s$s.log" "$S/logs/runai_job_s$s.log" \
        || { echo "FAILED: copy of s$s from Run:ai"; exit 1; }
    here=$(cd $D && sha256sum runs/$n/* logs/$n.log)
    there=$(remote "cd $R && sha256sum runs/$n/* logs/$n.log")
    [ "$here" = "$there" ] || { echo "FAILED: s$s's copy differs from Run:ai's"; exit 1; }
done
echo "$(date '+%F %T') copied five runs back (CREATE: $LEFT; Run:ai: $MOVED, checksums match)"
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
bash $D/causal/stage286/run286.sh score > $D/causal/stage286/logs/run_r285.log 2>&1 \
    && echo "$(date '+%F %T') stage 286 re-scored with R285 (causal/stage286/run/rules.txt)" \
    || echo "$(date '+%F %T') stage 286's re-score with R285 failed (causal/stage286/logs/run_r285.log)"

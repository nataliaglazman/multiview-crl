#!/bin/bash
# Stage 295 (NOTES.md, "The restarts"): is a run that was stopped and continued from its save on Run:ai's A100s the same
# run as an unbroken one? All 20 runs at x 0.63 were continued 1 to 5 times and none has an unbroken copy. CREATE's
# queued 8-unit job (39490604) trains four of them from start to end: seeds 6 (continued once on Run:ai), 8 (three times),
# 11 and 13 (five times). This script waits for them, copies their logs to logs/create_NAME.log and runs audit295.py,
# which compares model.pt on both clusters with the PC's copy and every shared log line. Read-only on both clusters.
#   setsid nohup bash causal/stage295/twins295.sh > causal/stage295/twins.log 2>&1 &     (from the study folder)
#   LETTER=a10 SEEDS="10 11" JOB=0 OUT=/tmp/twins_test.txt bash causal/stage295/twins295.sh      (a test: finished pairs)
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage295
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
RC=/scratch/users/k24058220/crl-2/multiview-crl/$D
LETTER=${LETTER:-a63} UNITS=${UNITS:-8} SEEDS=${SEEDS:-6 8 11 13} JOB=${JOB:-39490604} OUT=${OUT:-$S/run/twins.txt}
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_s295${LETTER}_abl_codebatch_predict1_c${UNITS}_20k_a100
[ "$JOB" = 0 ] || echo $$ > $S/twins.pid
cr() { ssh -o BatchMode=yes -o ConnectTimeout=30 -o ControlPath=/run/user/$(id -u)/cm-create create "$@"; }
want=$(wc -w <<< "$SEEDS") gone=0 began=$(date +%s) last=
while true; do
    got=$(cr "cd $RC/logs; n=0; for s in $SEEDS; do [ \"\$(tail -c 300 ${P}_s\$s.log 2> /dev/null | tr -d '\\0' | tail -1)\" = DONE ] && n=\$((n + 1)); done; echo \"\$n \$(squeue -h -j $JOB -o %T 2> /dev/null | head -1)\"; echo OK" 2> /dev/null)
    if [ "$(tail -1 <<< "$got")" = OK ]; then
        read -r n state <<< "$(head -1 <<< "$got")"
        line="$n of $want finished on CREATE; job $JOB: ${state:-not in the queue}"
        [ "$line" = "$last" ] || echo "$(date '+%F %H:%M') $line"
        last=$line
        [ "$n" = "$want" ] && break
        if [ -z "$state" ]; then gone=$((gone + 1)); else gone=0; fi
        [ $gone -ge 3 ] && { echo "$(date '+%F %H:%M') the job has left the queue and copies are missing"; break; }
    else
        [ "$last" = unreachable ] || echo "$(date '+%F %H:%M') CREATE not reached; trying on"
        last=unreachable
    fi
    [ $(( ($(date +%s) - began) / 3600 )) -ge "${MAXH:-240}" ] && { echo "$(date '+%F %H:%M') stopped after ${MAXH:-240} hours"; break; }
    sleep "${EVERY:-1200}"
done
if [ "$JOB" != 0 ]; then
    for s in $SEEDS; do scp -q -o BatchMode=yes -o ControlPath=/run/user/$(id -u)/cm-create "create:$RC/logs/${P}_s$s.log" "$S/logs/create_${P}_s$s.log" 2> /dev/null; done
fi
{ echo "Unbroken copies on CREATE against the runs continued on Run:ai: $LETTER, $UNITS units, seeds $SEEDS ($(date '+%F %H:%M'))"
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 $PY $S/audit295.py "$LETTER"; } > "$OUT" 2>&1
code=$?
echo "$(date '+%F %H:%M') STAGE 295 TWINS COMPARED (the audit's exit code: $code)"
cat "$OUT"

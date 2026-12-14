#!/bin/bash
# Stage 176: waits for burden-s176-s42, -s1 and -s2 (polls every five minutes) until one log says DONE (the job that
# ran the maps), any shows a traceback, a failure or an ID refusal, or nothing changes for QUIET minutes (default 180,
# long enough for a job queued behind others); then copies back score.json, maps.npz (only if the job's own check
# passed), the training records and the logs, each text file first checked on the cluster for anything shaped like an
# ADNI subject ID.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage176/out
LOGS="$R/adni/logs/stage176_s42.log $R/adni/logs/stage176_s1.log $R/adni/logs/stage176_s2.log"
QUIET=${QUIET:-180}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    done_=$(remote "cat $LOGS 2> /dev/null | grep -c 'stage 176 DONE'")
    errors=$(remote "cat $LOGS 2> /dev/null | grep -c -E 'Traceback|failed:|holds a subject ID|maps.npz holds'")
    fresh=$(remote "find $LOGS $R/adni/stage176 -type f -mmin -$QUIET 2> /dev/null | head -1")
    status=$(remote "for f in $LOGS; do [ -f \$f ] && tail -n 1 \$f | cut -c1-70 || echo pending; done" \
        | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | paste -sd '|')
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $status"
    [ "${done_:-0}" -gt 0 ] && break
    [ "${errors:-0}" -gt 0 ] && break
    started=$(remote "ls $LOGS 2> /dev/null | head -1")
    [ -n "$started" ] && [ -z "$fresh" ] && break
    sleep 300
done
mkdir -p "$OUT/logs" "$OUT/training"
files=$(remote "cd $R/adni/stage176 && ls score.json maps_check.txt training_*.json logs/*.log 2> /dev/null")
for f in $files ../logs/stage176_s42.log ../logs/stage176_s1.log ../logs/stage176_s2.log; do
    n=$(remote "if [ -f $R/adni/stage176/$f ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage176/$f; else echo missing; fi")
    case "$f" in training_*) dest=$OUT/training/ ;; logs/*|../logs/*) dest=$OUT/logs/ ;; *) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/stage176/$f" "$dest" && echo "copied $f";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/maps_check.txt" ] && grep -q '^ok:' "$OUT/maps_check.txt"; then
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage176/maps.npz" "$OUT/" && echo "copied maps.npz"
else echo "maps.npz not copied: the job's check did not pass"; fi
for f in $LOGS; do remote "tail -n 4 $f 2> /dev/null" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'; done

#!/bin/bash
# Stage 117b: waits for burden-s117b (polls every 3 minutes) until its log says DONE, shows a traceback or a missing
# input, or stops changing for QUIET minutes (default 60). Then copies back the aggregate reports only
# (graphs_117b.json, s117b.txt and the job log), each first checked on the cluster for anything shaped like an ADNI
# subject ID.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage117
QUIET=${QUIET:-60}
JOB=${JOB:-burden-s117b}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
log=$R/adni/logs/stage117b.log
while true; do
    last=$(remote "tail -n 1 $log 2> /dev/null")
    errors=$(remote "cat $log $R/adni/stage117/logs/full_graph.log 2> /dev/null | grep -c -E 'Traceback|^missing'")
    fresh=$(remote "find $log $R/adni/stage117 -type f -mmin -$QUIET 2> /dev/null | head -1")
    phase=$(remote "runai training standard describe $JOB --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
    progress=$(remote "tail -n 1 $R/adni/stage117/logs/full_graph.log 2> /dev/null | cut -c1-60")
    echo "$(date +%H:%M) phase ${phase:-?}, ${errors:-0} errors: ${last:-no log yet} [${progress}]"
    case "$last" in *"stage 117b DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 180
done
for f in "$R/adni/stage117/graphs_117b.json" "$R/adni/stage117/s117b.txt" "$log"; do
    n=$(remote "test -f $f && grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $f")
    if [ "$n" = 0 ]; then
        scp -q -o BatchMode=yes "$HOST:$f" "$OUT/"
        echo "copied $(basename "$f")"
    else
        echo "not copied ($n lines shaped like a subject ID, or missing): $f"
    fi
done
remote "tail -n 20 $R/adni/stage117/logs/full_graph.log 2> /dev/null" | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | tail -n 8

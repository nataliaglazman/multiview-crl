#!/bin/bash
# Stage 129: waits for burden-s129 (polls every minute) until its log's last line says DONE, or a log shows a
# traceback or a missing input, or nothing changes for QUIET minutes (default 30). Then copies back the job log and
# the s129*.json and s129*.txt reports (aggregates) into stage129/, each first checked on the cluster for anything
# shaped like an ADNI subject ID.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage129
LOG=adni/logs/stage129.log
QUIET=${QUIET:-30}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage129/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing'")
    fresh=$(remote "find $R/$LOG $R/adni/stage129 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 60
done
for f in $(remote "cd $R/adni/stage129 && ls s129*.txt chart_*.json */s129*.json */s129*.txt 2> /dev/null"); do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage129/$f")
    mkdir -p "$OUT/$(dirname "$f")"
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/stage129/$f" "$OUT/$f" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID): $f"; fi
done
n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$LOG")
[ "$n" = 0 ] && scp -q -o BatchMode=yes "$HOST:$R/$LOG" "$OUT/" && echo "copied stage129.log"
remote "tail -n 12 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'

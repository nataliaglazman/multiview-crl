#!/bin/bash
# Stage 119: waits for one Run:ai job (polls every 3 minutes) until its log's last line says DONE, a log shows a
# traceback or a missing input, or nothing changes for QUIET minutes (default 60). Then copies back the job log and
# FILES (aggregate reports, paths under the experiment folder), each first checked on the cluster for anything shaped
# like an ADNI subject ID.
#   JOB=burden-s119-charts LOG=adni/logs/stage119_charts.log bash wait_s119.sh
#   JOB=burden-s119-c64 LOG=adni/logs/stage119_c64.log PROGRESS=adni/stage119/c64/logs/score.log \
#       COPY_TO=c64 FILES="adni/stage119/c64/s119.json adni/stage119/c64/s119.txt" bash wait_s119.sh
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage119/${COPY_TO:-}
QUIET=${QUIET:-60}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
log=$R/$LOG
watch="$log ${PROGRESS:+$R/$PROGRESS}"
mkdir -p "$OUT"
while true; do
    last=$(remote "tail -n 1 $log 2> /dev/null")
    errors=$(remote "cat $watch 2> /dev/null | grep -c -E 'Traceback|^missing'")
    fresh=$(remote "find $watch -type f -mmin -$QUIET 2> /dev/null | head -1")
    phase=$(remote "runai training standard describe $JOB --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
    progress=$(remote "tail -n 1 ${PROGRESS:+$R/$PROGRESS} $log 2> /dev/null | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | tail -n 1 | cut -c1-70")
    echo "$(date +%H:%M) phase ${phase:-?}, ${errors:-0} errors: ${last:0:70} [${progress}]"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 180
done
for f in ${FILES:-} $LOG; do
    n=$(remote "test -f $R/$f && grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    if [ "$n" = 0 ]; then
        scp -q -o BatchMode=yes "$HOST:$R/$f" "$OUT/"
        echo "copied $(basename "$f")"
    else
        echo "not copied ($n lines shaped like a subject ID, or missing): $f"
    fi
done
remote "tail -n 12 $watch 2> /dev/null" | grep -vE '[0-9]{3}_S_[0-9]{3,5}' | tail -n 12

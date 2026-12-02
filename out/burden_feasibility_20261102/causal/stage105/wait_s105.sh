#!/bin/bash
# Stage 105: waits for burden-s105b on the cluster (polls every 10 minutes), then copies back its aggregate reports
# only: score.json (R2s, intervals, site accuracies and counts), s105.txt and the job log. The anchor table, the twins
# and the score log stay on the cluster.
# Start it once adni/logs/stage105.log exists. It stops on the log's "stage 105 DONE" line, on a traceback in the
# job's logs (counted on the cluster, never copied), or when none of the job's output has changed for QUIET minutes
# (default 90: the score step writes once per subject group, and the job log not at all while it scores). It never
# stops on Run:ai's phase, which can say Failed for a running job (2 Dec: burden-s106 ran to DONE while describe said
# Failed); the phase is only printed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage105
QUIET=${QUIET:-90}
JOB=${JOB:-burden-s105b} # resubmitted under this name on 2 Dec; burden-s105 stuck in Deleting and never ran
LOG=$R/adni/logs/stage105.log
mkdir -p "$OUT/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -1 $LOG 2> /dev/null")
    phase=$(remote "runai training standard describe $JOB --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
    errors=$(remote "cat $LOG $R/adni/stage105/logs/score.log $R/adni/stage105/s105.txt 2> /dev/null | grep -c Traceback")
    fresh=$(remote "find $LOG $R/adni/stage105 -type f ! -name anchors.csv -mmin -$QUIET 2> /dev/null | head -1")
    if [ -n "$fresh" ]; then state="output changed within $QUIET min"; else state="no output change for $QUIET min"; fi
    echo "$(date +%H:%M) phase ${phase:-?}, ${errors:-0} tracebacks, $state: ${last:-no log yet}"
    case "$last" in *"stage 105 DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 600
done
scp -q -o BatchMode=yes "$HOST:$LOG" "$OUT/logs/"
scp -q -o BatchMode=yes "$HOST:$R/adni/stage105/score.json" "$HOST:$R/adni/stage105/s105.txt" "$OUT/" 2> /dev/null
echo "copied: $(ls "$OUT" | tr '\n' ' ')"
tail -3 "$OUT/logs/stage105.log"

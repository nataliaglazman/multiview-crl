#!/bin/bash
# Stage 109: waits for burden-s109-c48 and burden-s109-c64 (polls every 10 minutes), then copies back their aggregate
# reports only: the TwoNN JSONs and logs, the two job logs and the six training logs. Runs and exports stay on the
# cluster. A width stops on its "stage 109 cU DONE" line, on its "fewer than 2 of 3" line, on a traceback in its job or
# TwoNN log, or when none of its output has changed for QUIET minutes (default 90). It never stops on Run:ai's phase,
# which can say Failed for a running job (2 Dec, burden-s106); the phase is only printed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage109
QUIET=${QUIET:-90}
mkdir -p "$OUT/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
pending="48 64"
while [ -n "$pending" ]; do
    still=""
    for u in $pending; do
        log=$R/adni/logs/stage109_c$u.log
        runs="$R/adni/logs/adni_codebatch_predict1_c${u}_20k_s*.log"
        last=$(remote "tail -1 $log 2> /dev/null")
        phase=$(remote "runai training standard describe burden-s109-c$u --project nglazman 2> /dev/null \
            | awk '/^Phase:/{print \$2}'")
        errors=$(remote "cat $log $R/adni/stage109/c$u/logs/*.log 2> /dev/null | grep -c Traceback")
        fresh=$(remote "find $log $runs $R/adni/stage109/c$u -type f -mmin -$QUIET 2> /dev/null | head -1")
        state=$([ -n "$fresh" ] && echo "changing" || echo "no change for $QUIET min")
        step=$(remote "tail -qn 1 $runs 2> /dev/null | cut -c1-60 | tr '\n' '|'")
        echo "$(date +%H:%M) c$u: phase ${phase:-?}, ${errors:-0} tracebacks, $state: ${last:-no log yet} [${step}]"
        case "$last" in *"stage 109 c$u DONE"* | *"fewer than 2 of 3"*) continue ;; esac
        [ "${errors:-0}" -gt 0 ] && continue
        [ -n "$last" ] && [ -z "$fresh" ] && continue
        still="$still $u"
    done
    pending=${still# }
    [ -n "$pending" ] && sleep 600
done
for u in 48 64; do
    scp -q -o BatchMode=yes "$HOST:$R/adni/logs/stage109_c$u.log" \
        "$HOST:$R/adni/logs/adni_codebatch_predict1_c${u}_20k_s*.log" "$OUT/logs/" 2> /dev/null
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage109/c$u/twonn_c$u.json" "$OUT/" 2> /dev/null
    scp -q -o BatchMode=yes "$HOST:$R/adni/stage109/c$u/logs/twonn.log" "$OUT/logs/twonn_c$u.log" 2> /dev/null
done
echo "copied: $(ls "$OUT" "$OUT/logs" | tr '\n' ' ')"
for u in 48 64; do tail -2 "$OUT/logs/stage109_c$u.log" 2> /dev/null; done

#!/bin/bash
# Stage 110: waits (polling every 10 minutes) until the ten plain-InfoNCE runs log DONE on the cluster, then copies
# them and their logs into runs/ and logs/ (the names are new on both machines; submit.sh checked) and the two job logs
# into causal/stage110/logs/, then starts score.sh. It stops early on a traceback in a run's log, or when no run's log
# has changed for QUIET minutes (default 90). It never stops on Run:ai's phase, which can say Failed for a running job
# (2 Dec, burden-s106); the phase is only printed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_c8_20k_a100
SEEDS="6 7 8 9 10 11 12 13 14 15"
QUIET=${QUIET:-90}
mkdir -p "$D/causal/stage110/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    done_n=$(remote "cd $R/logs && for s in $SEEDS; do tail -1 ${P}_s\$s.log 2> /dev/null; echo; done" | grep -cx DONE)
    errors=$(remote "cat $R/logs/${P}_s*.log 2> /dev/null | grep -c Traceback")
    started=$(remote "ls $R/logs/${P}_s*.log 2> /dev/null | wc -l")
    fresh=$(remote "find $R/logs -name '${P}_s*.log' -mmin -$QUIET 2> /dev/null | head -1")
    phases=$(for tag in a b; do remote "runai training standard describe burden-s110-$tag --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'"; done | tr '\n' ' ')
    step=$(remote "grep -h '^step' $R/logs/${P}_s6.log 2> /dev/null | tail -1 | cut -c1-60")
    echo "$(date +%H:%M) $done_n of 10 DONE; ${errors:-0} tracebacks; phases ${phases:-?}; s6: ${step:-no step yet}"
    [ "$done_n" = 10 ] && break
    [ "${errors:-0}" -gt 0 ] && { echo "a run raised a traceback"; break; }
    [ "${started:-0}" -gt 0 ] && [ -z "$fresh" ] && { echo "no run log changed for $QUIET minutes"; break; }
    sleep 600
done
for s in $SEEDS; do
    n=${P}_s$s
    if remote "grep -qx DONE $R/logs/$n.log"; then
        [ -e "$D/runs/$n" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/"
    else
        echo "s$s did not finish"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
scp -q -o BatchMode=yes "$HOST:$R/logs/stage110_a.log" "$HOST:$R/logs/stage110_b.log" "$D/causal/stage110/logs/" \
    2> /dev/null
echo "$(date +%H:%M) copied: $(ls -d "$D"/runs/${P}_s* 2> /dev/null | wc -l) runs"
if [ "$(ls -d "$D"/runs/${P}_s* 2> /dev/null | wc -l)" = 10 ]; then
    bash "$D/causal/stage110/score.sh"
else
    echo "not scoring: rule P reads all ten seeds (rerun the missing ones once)"
fi

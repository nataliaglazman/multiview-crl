#!/bin/bash
# Stage 111: waits (polling every 10 minutes) until the twenty Euclidean-loss runs log DONE on the cluster, then copies
# them and their logs into runs/ and logs/ (the names are new on both machines; submit.sh checked) and the four job
# logs into causal/stage111/logs/, then starts score.sh. It stops early on a traceback in a run's log, or when no run's
# log has changed for QUIET minutes (default 90). It never stops on Run:ai's phase, which can say Failed for a running
# job (2 Dec, burden-s106); the phase is only printed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
E=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_euc_c8_20k_a100
EP=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_plain_euc_c8_20k_a100
SEEDS="6 7 8 9 10 11 12 13 14 15"
QUIET=${QUIET:-90}
mkdir -p "$D/causal/stage111/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
names() { for p in $E $EP; do for s in $SEEDS; do echo "${p}_s$s"; done; done; }
while true; do
    done_n=$(remote "cd $R/logs && for n in $(names | tr '\n' ' '); do tail -1 \$n.log 2> /dev/null; echo; done" \
        | grep -cx DONE)
    errors=$(remote "cat $R/logs/${E}_s*.log $R/logs/${EP}_s*.log 2> /dev/null | grep -c Traceback")
    started=$(remote "ls $R/logs/${E}_s*.log $R/logs/${EP}_s*.log 2> /dev/null | wc -l")
    fresh=$(remote "find $R/logs \( -name '${E}_s*.log' -o -name '${EP}_s*.log' \) -mmin -$QUIET 2> /dev/null | head -1")
    phases=$(for tag in e-a e-b p-a p-b; do remote "runai training standard describe burden-s111-$tag --project nglazman \
        2> /dev/null | awk '/^Phase:/{print \$2}'"; done | tr '\n' ' ')
    step=$(remote "grep -h '^step' $R/logs/${E}_s6.log 2> /dev/null | tail -1 | cut -c1-60")
    echo "$(date +%H:%M) $done_n of 20 DONE; ${errors:-0} tracebacks; phases ${phases:-?}; E s6: ${step:-no step yet}"
    [ "$done_n" = 20 ] && break
    [ "${errors:-0}" -gt 0 ] && { echo "a run raised a traceback"; break; }
    [ "${started:-0}" -gt 0 ] && [ -z "$fresh" ] && { echo "no run log changed for $QUIET minutes"; break; }
    sleep 600
done
for n in $(names); do
    if remote "grep -qx DONE $R/logs/$n.log"; then
        [ -e "$D/runs/$n" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/"
    else
        echo "$n did not finish"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
for tag in e-a e-b p-a p-b; do
    scp -q -o BatchMode=yes "$HOST:$R/logs/stage111_$tag.log" "$D/causal/stage111/logs/" 2> /dev/null
done
copied=$(ls -d "$D"/runs/${E}_s* "$D"/runs/${EP}_s* 2> /dev/null | wc -l)
echo "$(date +%H:%M) copied: $copied runs"
if [ "$copied" = 20 ]; then
    bash "$D/causal/stage111/score.sh"
else
    echo "not scoring: rule L reads all ten seeds of each arm (rerun the missing ones once)"
fi

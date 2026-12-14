#!/bin/bash
# Stage 145 C: waits (polling every 10 minutes) until the five crop-trained runs log DONE on the cluster, then copies
# them and their logs into runs/ and logs/ (the names are new on both machines; submit.sh checked) and the job log into
# causal/stage145/logs/, then starts score.sh. It stops early on a traceback in a run's log, or when no run's log has
# changed for QUIET minutes (default 90). It never stops on Run:ai's phase, which can say Failed for a running job
# (2 Dec, burden-s106); the phase is only printed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage145
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_crop4_restail_t104_causal_nofield_fixedpos_codebatch_c8x4_20k_a100
SEEDS="81 82 83 84 85"
QUIET=${QUIET:-90}
mkdir -p "$S/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
names() { for s in $SEEDS; do echo "${P}_s$s"; done; }
while true; do
    done_n=$(remote "cd $R/logs && for n in $(names | tr '\n' ' '); do tail -1 \$n.log 2> /dev/null; echo; done" \
        | grep -cx DONE)
    errors=$(remote "cat $R/logs/${P}_s*.log 2> /dev/null | grep -c Traceback")
    started=$(remote "ls $R/logs/${P}_s*.log 2> /dev/null | wc -l")
    fresh=$(remote "find $R/logs -name '${P}_s*.log' -mmin -$QUIET 2> /dev/null | head -1")
    phase=$(remote "runai training standard describe burden-s145-crops --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'")
    step=$(remote "grep -h '^step' $R/logs/${P}_s81.log 2> /dev/null | tail -1 | cut -c1-70")
    echo "$(date +%H:%M) $done_n of 5 DONE; ${errors:-0} tracebacks; phase ${phase:-?}; s81: ${step:-no step yet}"
    [ "$done_n" = 5 ] && break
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
scp -q -o BatchMode=yes "$HOST:$R/logs/stage145_crops.log" "$S/logs/" 2> /dev/null
copied=$(ls -d "$D"/runs/${P}_s* 2> /dev/null | wc -l)
echo "$(date +%H:%M) copied: $copied runs"
if [ "$copied" = 5 ]; then
    bash "$S/score.sh"
else
    echo "not scoring: rules C1 and C2 read all five seeds (rerun the missing ones once)"
fi

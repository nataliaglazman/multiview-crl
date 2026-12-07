#!/bin/bash
# Stage 123: waits (polling every 10 minutes) until the twenty reconstruction runs log DONE on the cluster, then copies
# them and their logs into runs/ and logs/ (the names are new on both machines; submit.sh checked) and the four job logs
# into causal/stage123/logs/, then starts score.sh. It stops early on a traceback in a run's log, or when no run's log
# has changed for QUIET minutes (default 90). Run:ai's phase is only printed (it can say Failed for a running job).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
A=ssl_ae_recon_restail_t104_causal_nofield_fixedpos
QUIET=${QUIET:-90}
mkdir -p "$D/causal/stage123/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
names() {
    for s in 6 7 8 9 10 11 12 13 14 15; do echo "${A}_c8_20k_a100_s$s"; done
    for s in 66 67 68 69 70 71 72 73 74 75; do echo "${A}_c10_20k_a100_s$s"; done
}
while true; do
    done_n=$(remote "cd $R/logs && for n in $(names | tr '\n' ' '); do tail -1 \$n.log 2> /dev/null; echo; done" \
        | grep -cx DONE)
    errors=$(remote "cat $R/logs/${A}_c*.log 2> /dev/null | grep -c Traceback")
    started=$(remote "ls $R/logs/${A}_c*.log 2> /dev/null | wc -l")
    fresh=$(remote "find $R/logs -name '${A}_c*.log' -mmin -$QUIET 2> /dev/null | head -1")
    phases=$(for tag in ae8-a ae8-b ae10-a ae10-b; do remote "runai training standard describe burden-s123-$tag \
        --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'"; done | tr '\n' ' ')
    step=$(remote "grep -h '^step' $R/logs/${A}_c8_20k_a100_s6.log 2> /dev/null | tail -1 | cut -c1-80")
    echo "$(date +%H:%M) $done_n of 20 DONE; ${errors:-0} tracebacks; phases ${phases:-?}; AE8 s6: ${step:-no step yet}"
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
for tag in ae8-a ae8-b ae10-a ae10-b; do
    scp -q -o BatchMode=yes "$HOST:$R/logs/stage123_$tag.log" "$D/causal/stage123/logs/" 2> /dev/null
done
copied=$(ls -d "$D"/runs/${A}_c* 2> /dev/null | wc -l)
echo "$(date +%H:%M) copied: $copied runs"
if [ "$copied" = 20 ]; then
    bash "$D/causal/stage123/score.sh"
else
    echo "not scoring: the rules read all ten seeds of each arm (rerun the missing ones once)"
fi

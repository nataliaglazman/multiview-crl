#!/bin/bash
# Stage 136: waits (polling every 10 minutes) until the five 16-unit reconstruction runs log DONE on the cluster, then
# copies them and their logs into runs/ and logs/ (the names are new on both machines; submit_s136.sh checked) and the
# job log into causal/stage136/logs/, then starts score_s136.sh. It stops early on a traceback in a run's log, or when
# no run's log has changed for QUIET minutes (default 90). Run:ai's phase is only printed (it can say Failed for a
# running job). Stage 123's wait.sh, for one job.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
A=ssl_ae_recon_restail_t104_causal_nofield_fixedpos
QUIET=${QUIET:-90}
JOB=${JOB:-burden-s136-ae16}  # the rerun's job is burden-s136-ae16-r1 (resubmit_s136.sh)
mkdir -p "$D/causal/stage136/logs"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
names() { for s in 76 77 78 79 80; do echo "${A}_c16_20k_a100_s$s"; done; }
while true; do
    done_n=$(remote "cd $R/logs && for n in $(names | tr '\n' ' '); do tail -1 \$n.log 2> /dev/null; echo; done" \
        | grep -cx DONE)
    errors=$(remote "cat $R/logs/${A}_c16_*.log 2> /dev/null | grep -c Traceback")
    started=$(remote "ls $R/logs/${A}_c16_*.log 2> /dev/null | wc -l")
    fresh=$(remote "find $R/logs -name '${A}_c16_*.log' -mmin -$QUIET 2> /dev/null | head -1")
    phase=$(remote "runai training standard describe $JOB --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'")
    step=$(remote "grep -h '^step' $R/logs/${A}_c16_20k_a100_s76.log 2> /dev/null | tail -1 | cut -c1-80")
    echo "$(date +%H:%M) $done_n of 5 DONE; ${errors:-0} tracebacks; phase ${phase:-?}; AE16 s76: ${step:-no step yet}"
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
scp -q -o BatchMode=yes "$HOST:$R/logs/stage136_ae16.log" "$D/causal/stage136/logs/" 2> /dev/null
copied=$(ls -d "$D"/runs/${A}_c16_* 2> /dev/null | wc -l)
echo "$(date +%H:%M) copied: $copied runs"
if [ "$copied" = 5 ]; then
    bash "$D/causal/stage136/score_s136.sh"
else
    echo "not scoring: the rules read all five seeds (rerun the missing ones once)"
fi

#!/bin/bash
# Stage 100: waits (polling every 10 minutes) until the ten AnInfoNCE runs log DONE on the cluster, or either job stops,
# then copies the finished runs and their logs into runs/ and logs/ (the names are new on both machines; submit.sh
# checked) and the two job logs into causal/stage100/logs/. It does not score: scoring waits for the other session's
# stage 99 scoring to finish (score.sh).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_aninfonce_c8_20k_a100
SEEDS="6 7 8 9 10 11 12 13 14 15"
mkdir -p "$D/causal/stage100/logs"
while true; do
    done_n=$(ssh -o BatchMode=yes "$HOST" "cd $R/logs && for s in $SEEDS; do tail -1 ${P}_s\$s.log 2> /dev/null; echo; done" | grep -cx DONE)
    phases=$(for tag in a b; do ssh -o BatchMode=yes "$HOST" "runai training standard describe burden-s100-$tag --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'"; done | tr '\n' ' ')
    step=$(ssh -o BatchMode=yes "$HOST" "grep -h '^step' $R/logs/${P}_s6.log 2> /dev/null | tail -1 | cut -c1-60")
    echo "$(date +%H:%M) $done_n of 10 DONE; phases ${phases:-?}; s6: ${step:-no step yet}"
    [ "$done_n" = 10 ] && break
    case "$phases" in *Failed* | *Error* | *Succeeded*Succeeded* | *Completed*Completed*) break ;; esac
    sleep 600
done
for s in $SEEDS; do
    n=${P}_s$s
    if ssh -o BatchMode=yes "$HOST" "grep -qx DONE $R/logs/$n.log"; then
        [ -e "$D/runs/$n" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/"
    else
        echo "s$s did not finish"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
scp -q -o BatchMode=yes "$HOST:$R/logs/stage100_a.log" "$HOST:$R/logs/stage100_b.log" "$D/causal/stage100/logs/" 2> /dev/null
echo "$(date +%H:%M) copied: $(ls -d "$D"/runs/${P}_s* 2> /dev/null | wc -l) runs"

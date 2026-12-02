#!/bin/bash
# Stage 97: wait (polling every 10 minutes) until all ten runs log DONE on the cluster, then score (score_stage97.sh
# with FETCH=1). Stops without scoring if a stage 97 job is listed as failed, a run's log shows a Python error, or 30
# hours pass.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c10_20k_a100
NAMES=""
for s in 66 67 68 69 70 71 72 73 74 75; do NAMES="$NAMES ${P}_s$s"; done
deadline=$(( $(date +%s) + 30 * 3600 ))
while true; do
    if ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "runai training list --project nglazman 2>/dev/null | grep s97 | grep -q Failed"; then
        echo "$(date '+%d %H:%M') a stage 97 job failed; not scoring"
        exit 1
    fi
    state=$(ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd $REMOTE && done=0; err=0; for x in $NAMES; do grep -qx DONE logs/\$x.log 2>/dev/null && done=\$((done+1)); grep -q Traceback logs/\$x.log 2>/dev/null && err=1; done; echo \$done \$err" 2>/dev/null || echo "? ?")
    echo "$(date '+%d %H:%M') runs done, error: $state"
    set -- $state
    [ "$2" = 1 ] && { echo "a run's log shows a Python error; not scoring"; exit 1; }
    [ "$1" = 10 ] && break
    [ "$(date +%s)" -gt "$deadline" ] && { echo "30 hours passed; not scoring"; exit 1; }
    sleep 600
done
echo "$(date '+%d %H:%M') scoring stage 97"
FETCH=1 bash $D/causal/stage97/score_stage97.sh > $D/causal/stage97/score.log 2>&1
echo "$(date '+%d %H:%M') score_stage97.sh exit $?"
tail -30 $D/causal/stage97/score.log

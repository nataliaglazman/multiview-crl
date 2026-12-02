#!/bin/bash
# Stage 93: wait (polling every 10 minutes) until all three runs log DONE on the cluster, then score (score_stage93.sh
# with FETCH=1). Stops without scoring if the job is listed as failed, a run's log shows a Python error, or 30 hours pass.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k
NAMES=""
for lr in 1e-4 3e-4 1e-3; do NAMES="$NAMES ${P}_plus20k_lr${lr}_a100_s4"; done
deadline=$(( $(date +%s) + 30 * 3600 ))
while true; do
    if ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "runai training list --project nglazman 2>/dev/null | grep s93 | grep -q Failed"; then
        echo "$(date '+%d %H:%M') the stage 93 job failed; not scoring"
        exit 1
    fi
    state=$(ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd $REMOTE && done=0; err=0; steps=''; for x in $NAMES; do grep -qx DONE logs/\$x.log 2>/dev/null && done=\$((done+1)); grep -q Traceback logs/\$x.log 2>/dev/null && err=1; steps=\"\$steps \$(grep -o '^step *[0-9]*' logs/\$x.log 2>/dev/null | tail -1 | tr -s ' ' | cut -d' ' -f2)\"; done; echo \"\$done \$err\$steps\"" 2>/dev/null || echo "? ?")
    echo "$(date '+%d %H:%M') done, error, steps: $state"
    set -- $state
    [ "$2" = 1 ] && { echo "a run's log shows a Python error; not scoring"; exit 1; }
    [ "$1" = 3 ] && break
    [ "$(date +%s)" -gt "$deadline" ] && { echo "30 hours passed; not scoring"; exit 1; }
    sleep 600
done
echo "$(date '+%d %H:%M') scoring stage 93"
FETCH=1 bash $D/causal/stage93/score_stage93.sh > $D/causal/stage93/score.log 2>&1
echo "$(date '+%d %H:%M') score_stage93.sh exit $?"
tail -20 $D/causal/stage93/score.log

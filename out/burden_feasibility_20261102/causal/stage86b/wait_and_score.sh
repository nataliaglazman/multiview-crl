#!/bin/bash
# Stage 86b: wait (polling every 10 minutes) until the continued run logs DONE on the cluster, then score
# (score_stage86b.sh with FETCH=1). Stops without scoring if the job is listed as failed, its log shows a Python
# error, or 30 hours pass.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
n=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k_a100_s4
deadline=$(( $(date +%s) + 30 * 3600 ))
while true; do
    if ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "runai training list --project nglazman 2>/dev/null | grep s86b | grep -q Failed"; then
        echo "$(date '+%d %H:%M') the stage 86b job failed; not scoring"
        exit 1
    fi
    state=$(ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd $REMOTE && if grep -qx DONE logs/$n.log 2>/dev/null; then echo done; elif grep -q Traceback logs/$n.log 2>/dev/null; then echo error; else echo \"running \$(grep -o '^step *[0-9]*' logs/$n.log 2>/dev/null | tail -1)\"; fi" 2>/dev/null || echo "?")
    echo "$(date '+%d %H:%M') $state"
    [ "$state" = done ] && break
    [ "$state" = error ] && { echo "the run's log shows a Python error; not scoring"; exit 1; }
    [ "$(date +%s)" -gt "$deadline" ] && { echo "30 hours passed; not scoring"; exit 1; }
    sleep 600
done
echo "$(date '+%d %H:%M') scoring stage 86b"
FETCH=1 bash $D/causal/stage86b/score_stage86b.sh > $D/causal/stage86b/score.log 2>&1
echo "$(date '+%d %H:%M') score_stage86b.sh exit $?"
tail -20 $D/causal/stage86b/score.log

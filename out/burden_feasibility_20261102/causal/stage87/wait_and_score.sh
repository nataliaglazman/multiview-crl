#!/bin/bash
# Stage 87: wait (polling every 10 minutes) until all fifteen runs log DONE on the cluster and stages 85's and 86's
# watchers have finished (their scoring is on the same PC), then score (score_stage87.sh with FETCH=1). Stops without
# scoring if a stage 87 job fails.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1
NAMES=""
for s in 56 57 58 59 60 61 62 63 64 65; do NAMES="$NAMES ${P}_c10_20k_a100_s$s"; done
for s in 56 57 58 59 60; do NAMES="$NAMES ${P}_c8_20k_a100_s$s"; done
while true; do
    if ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "runai training list --project nglazman 2>/dev/null | grep s87 | grep -q Failed"; then
        echo "$(date '+%d %H:%M') a stage 87 job failed; not scoring"
        exit 1
    fi
    n=$(ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd $REMOTE && c=0; for x in $NAMES; do grep -qx DONE logs/\$x.log 2>/dev/null && c=\$((c+1)); done; echo \$c" 2>/dev/null || echo "?")
    busy=$(pgrep -f "stage8[56]/wait_and_score.sh" > /dev/null && echo "stages 85-86 still pending or scoring" || echo "stages 85-86 done")
    echo "$(date '+%d %H:%M') runs done: $n of 15; $busy"
    if [ "$n" = 15 ] && [ "$busy" = "stages 85-86 done" ]; then break; fi
    sleep 600
done
echo "$(date '+%d %H:%M') scoring stage 87"
FETCH=1 bash $D/causal/stage87/score_stage87.sh > $D/causal/stage87/score.log 2>&1
echo "$(date '+%d %H:%M') score_stage87.sh exit $?"
tail -30 $D/causal/stage87/score.log

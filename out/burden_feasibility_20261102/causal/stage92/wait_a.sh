#!/bin/bash
# Stage 92 A: wait (polling every 10 minutes) until all ten runs log DONE on the cluster, then score them on the PC
# (score_a.sh with FETCH=1). Stops without scoring if a stage 92 job fails.
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
REMOTE=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_sections4_abl_codebatch_predict1_c11_20k_a100
NAMES=""
for s in 56 57 58 59 60 61 62 63 64 65; do NAMES="$NAMES ${P}_s$s"; done
while true; do
    if ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "runai training standard list --project nglazman 2> /dev/null | grep burden-s92 | grep -q Failed"; then
        echo "$(date '+%d %H:%M') a stage 92 job failed; not scoring"
        exit 1
    fi
    n=$(ssh -o BatchMode=yes -o ConnectTimeout=20 aicheadnode "cd $REMOTE && c=0; for x in $NAMES; do grep -qx DONE logs/\$x.log 2> /dev/null && c=\$((c+1)); done; echo \$c" 2> /dev/null || echo "?")
    echo "$(date '+%d %H:%M') runs done: $n of 10"
    [ "$n" = 10 ] && break
    sleep 600
done
echo "$(date '+%d %H:%M') scoring stage 92 A"
FETCH=1 bash $D/causal/stage92/score_a.sh > $D/causal/stage92/score_a.log 2>&1
echo "$(date '+%d %H:%M') score_a.sh exit $?"
tail -20 $D/causal/stage92/score_a.log

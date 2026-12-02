#!/bin/bash
# Stage 103: polls burden-s103-s4 every 30 minutes, logging the run's latest step, until its log ends in DONE or the job
# stops; then copies the run (with its checkpoints) and its log back to runs/ and logs/ (the name is new on both
# machines; submit.sh checked).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
NAME=ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1_c8_20k_plus40k_plus60k_plus60k_plus20k_lr1e-4_plus200k_a100_s4
while true; do
    last=$(ssh -o BatchMode=yes "$HOST" "tail -1 $R/logs/$NAME.log 2> /dev/null")
    step=$(ssh -o BatchMode=yes "$HOST" "grep -h '^step' $R/logs/$NAME.log 2> /dev/null | tail -1 | cut -c1-70")
    phase=$(ssh -o BatchMode=yes "$HOST" "runai training standard describe burden-s103-s4 --project nglazman 2> /dev/null | awk '/^Phase:/{print \$2}'")
    echo "$(date '+%d %H:%M') phase ${phase:-?}: ${step:-no step yet}"
    [ "$last" = DONE ] && break
    case "$phase" in Failed | Succeeded | Completed | Error) break ;; esac
    sleep 1800
done
[ -e "$D/runs/$NAME" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$NAME" "$D/runs/"
scp -q -o BatchMode=yes "$HOST:$R/logs/$NAME.log" "$D/logs/"
echo "$(date '+%d %H:%M') copied: $(ls "$D/runs/$NAME" | wc -l) files"

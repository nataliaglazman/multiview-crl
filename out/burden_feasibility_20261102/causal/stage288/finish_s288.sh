#!/bin/bash
# Stage 288 finisher, started 21 Dec 22:35 by hand: wait_s288.sh left at 22:29 after Run:ai's list dropped
# burden-s288-score for three polls (22:22-22:26) while the job's score.log was still advancing (anatomy "whole" written
# 22:25:56), so it copied a score.json without "anatomy" and did not read the rules. This waits for the job's own log
# to say "scoring DONE" (or an error line), then copies back the same files with the same subject-ID check and reads
# the rules into causal/stage288/rules.txt, as wait_s288.sh's last part does. Submits nothing. Gives up, reading
# nothing, if neither log changes for 50 minutes.
set -uo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage288
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
seen=""
still=0
done_ok=0
while true; do
    last=$(remote "tail -n 1 $R/adni/logs/stage288_score.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage288_score.log $R/adni/stage288/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|did not finish|REFUSED'")
    sizes=$(remote "stat -c '%s %Y' $R/adni/logs/stage288_score.log $R/adni/stage288/logs/score.log 2> /dev/null | tr '\n' ' '")
    echo "$(date '+%F %H:%M') ${errors:-0} errors; logs $sizes; $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"scoring DONE"*) done_ok=1; break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    if [ -n "$sizes" ] && [ "$sizes" = "$seen" ]; then still=$((still + 1)); else still=0; fi
    seen=$sizes
    [ "$still" -ge 25 ] && { echo "$(date '+%F %H:%M') neither log changed for 50 minutes: stopping, nothing read"; exit 1; }
    sleep 120
done
mkdir -p "$OUT/logs" "$OUT/curves" "$OUT/training"
files=$(remote "cd $R && ls adni/stage288/score.json adni/stage288/finals.txt adni/stage288/ae_losses.json \
    adni/stage288/curves/c*_s*.json adni/stage288/training_ae96_u*_s*.json adni/logs/stage288_*.log \
    adni/stage288/logs/*.log adni/logs/adni_n4_96_codebatch_predict0_c{256,128,64,32,16,8}_20k_j3_aeenc_scanonly_s*.log \
    2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt|*ae_losses.json) dest=$OUT/ ;; */curves/*) dest=$OUT/curves/ ;;
        */training_ae96_*) dest=$OUT/training/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ "$done_ok" = 1 ] && [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage222:$D/causal/stage251:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score288.py" rules "$OUT/score.json" --finals "$OUT/finals.txt" \
        --summary "$OUT/rules.txt" --json "$OUT/rules.json"
else
    echo "the scoring job did not say DONE, or score.json is incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') finish_s288.sh done"

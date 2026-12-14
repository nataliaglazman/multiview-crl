#!/bin/bash
# Stage 180: waits for burden-s180 (polls every two minutes) until its log says DONE, shows a traceback, a failed step
# or an ID refusal, or nothing changes for QUIET minutes (default 240: a 1 mm training view writes nothing for about
# half an hour); then copies back score.json, the training records and the logs, each first checked on the cluster
# for anything shaped like an ADNI subject ID, and reads the rules into causal/stage180/rules.txt.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage180
LOG=adni/logs/stage180.log
QUIET=${QUIET:-240}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage180/logs/score.log 2> /dev/null | grep -c -E 'Traceback|failed:|holds a subject ID'")
    fresh=$(remote "find $R/$LOG $R/adni/stage180 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:110}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 120
done
mkdir -p "$OUT/logs" "$OUT/training"
files=$(remote "cd $R/adni/stage180 && ls score.json training_ae192_u*_s*.json logs/*.log 2> /dev/null")
for f in $files "../logs/stage180.log"; do
    n=$(remote "if [ -f $R/adni/stage180/$f ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/adni/stage180/$f; else echo missing; fi")
    case "$f" in training_*) dest=$OUT/training/ ;; logs/*|../logs/*) dest=$OUT/logs/ ;; *) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/adni/stage180/$f" "$dest" && echo "copied $f";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/score.json" ] && grep -q '"blocks"' "$OUT/score.json"; then
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" \
        "$OUT/wide1mm.py" rules "$OUT/score.json" --training "$OUT/training" --summary "$OUT/rules.txt"
else echo "score.json is missing or incomplete: the rules are not read"; fi
echo "$(date '+%F %H:%M') wait_s180 finished"

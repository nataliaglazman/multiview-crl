#!/bin/bash
# Stage 177: waits for burden-s177a1 (polls every two minutes) until its log says DONE, shows a traceback, a missing
# input or an ID refusal, or nothing changes for QUIET minutes (default 120); then copies back score.json and the logs,
# each first checked on the cluster for anything shaped like an ADNI subject ID, and reads the rules into
# causal/stage177/a1/rules.txt.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage177/a1
LOG=adni/logs/stage177a1.log
QUIET=${QUIET:-120}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage177/a1/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing|holds a subject ID'")
    fresh=$(remote "find $R/$LOG $R/adni/stage177/a1/logs $R/adni/stage177/a1/score.json -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:110}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 120
done
mkdir -p "$OUT/logs"
for f in "adni/stage177/a1/score.json" "$LOG" "adni/stage177/a1/logs/score.log"; do
    n=$(remote "if [ -f $R/$f ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f; else echo missing; fi")
    dest=$OUT/
    [ "${f##*/}" = score.log ] && dest=$OUT/logs/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/score.json" ] && grep -q '"V1"' "$OUT/score.json"; then
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" \
        "$D/causal/stage177/verify.py" rules "$OUT/score.json" --s154 "$D/causal/stage154/score.json" --s157 "$D/causal/stage157/out/step4/described.json" \
        --summary "$OUT/rules.txt"
else echo "score.json is missing or incomplete: the rules are not read"; fi

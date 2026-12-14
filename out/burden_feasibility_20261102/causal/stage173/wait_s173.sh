#!/bin/bash
# Stage 173: waits for burden-s173 (polls every two minutes) until its log says DONE, shows a traceback, a missing
# input or an ID refusal, or nothing changes for QUIET minutes (default 120); then copies back score.json and the logs,
# each first checked on the cluster for anything shaped like an ADNI subject ID, and reads the rules into
# causal/stage173/rules.txt.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage173
LOG=adni/logs/stage173.log
QUIET=${QUIET:-120}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage173/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing|holds a subject ID'")
    fresh=$(remote "find $R/$LOG $R/adni/stage173/logs $R/adni/stage173/score.json -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:110}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    sleep 120
done
mkdir -p "$OUT/logs"
for f in "adni/stage173/score.json" "$LOG" "adni/stage173/logs/score.log"; do
    n=$(remote "if [ -f $R/$f ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f; else echo missing; fi")
    dest=$OUT/
    [ "${f##*/}" = score.log ] && dest=$OUT/logs/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/score.json" ] && grep -q '"L"' "$OUT/score.json"; then
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" \
        "$OUT/new_labels.py" rules "$OUT/score.json" --stage143 "$D/causal/stage143/score.json" \
        --stage148 "$D/causal/stage148/score.json" --summary "$OUT/rules.txt"
else echo "score.json is missing or incomplete: the rules are not read"; fi

#!/bin/bash
# Stage 187's scoring: waits for burden-s187-score (polls every two minutes) until its log says DONE, shows a traceback,
# a missing input or an ID refusal, nothing changes for QUIET minutes (default 120), or Run:ai says the job ended or is
# gone (three "not found" answers in a row: a just-submitted job answers it too). Then copies back score.json and the
# logs, each first checked on the cluster for anything shaped like an ADNI subject ID, and reads the rules into
# causal/stage187/rules.txt. Stages 185's and 188's wait scripts.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage187
LOG=adni/logs/stage187_score.log
QUIET=${QUIET:-120}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
gone=0
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage187/logs/score.log 2> /dev/null | grep -c -E 'Traceback|^missing|holds a subject ID'")
    fresh=$(remote "find $R/$LOG $R/adni/stage187/logs/score.log $R/adni/stage187/score.json -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:110}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    phase=$(remote "runai training standard describe burden-s187-score --project nglazman \
        2>&1 | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'")
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') Run:ai: not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
    sleep 120
done
mkdir -p "$OUT/logs"
for f in "adni/stage187/score.json" "$LOG" "adni/stage187/logs/score.log"; do
    n=$(remote "if [ -f $R/$f ]; then grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f; else echo missing; fi")
    dest=$OUT/
    [ "${f##*/}" = score.log ] && dest=$OUT/logs/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied (${n} lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
if [ -f "$OUT/score.json" ] && grep -q "\"own_heldout\"" "$OUT/score.json"; then
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "${PY:-$HOME/miniconda3/envs/monai_env/bin/python}" \
        "$OUT/retrain.py" rules "$OUT/score.json" --s185 "$D/causal/stage185/score.json" --summary "$OUT/rules.txt"
else echo "score.json is missing or incomplete: the rules are not read"; fi

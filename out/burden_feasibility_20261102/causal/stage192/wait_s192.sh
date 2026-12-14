#!/bin/bash
# Stage 192: waits for burden-s192 (polls every 2 minutes). Done at the wrapper log's DONE line; failed on a traceback
# or a subject-ID refusal, when Run:ai says it ended without DONE, or answers "not found" three times in a row (a new
# job says it too at first). Then it copies back the two score.json files, inputs.txt and the logs, each first checked on
# the cluster for anything shaped like an ADNI subject ID, and reads the rules on the PC: read192.py (gates, C1, G1),
# then stages 177 and 181's own rules on the rerun reports (described). Stage 189's watcher, trimmed.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage192
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
JOB=burden-s192
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
gone=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage192.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage192.log 2> /dev/null | grep -c -E 'Traceback|holds a subject ID'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"stage 192 DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of "$JOB")
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
done
mkdir -p "$OUT/out/v177" "$OUT/out/r181" "$OUT/logs"
files=$(remote "cd $R && ls adni/stage192/v177/score.json adni/stage192/r181/score.json adni/stage192/inputs.txt \
    adni/stage192/v177/logs/score.log adni/stage192/r181/logs/score.log adni/logs/stage192.log 2> /dev/null")
for f in $files; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    case "$f" in
        */v177/score.json) dest=$OUT/out/v177/ ;;
        */r181/score.json) dest=$OUT/out/r181/ ;;
        */inputs.txt) dest=$OUT/out/ ;;
        */v177/logs/score.log) dest=$OUT/logs/score177.log ;;
        */r181/logs/score.log) dest=$OUT/logs/score181.log ;;
        *) dest=$OUT/logs/ ;;
    esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID): $f"; fi
done
if [ -f "$OUT/out/v177/score.json" ] && [ -f "$OUT/out/r181/score.json" ] && [ -f "$OUT/out/inputs.txt" ]; then
    "$PY" "$OUT/read192.py" --v177 "$OUT/out/v177/score.json" --r181 "$OUT/out/r181/score.json" \
        --old177 "$D/causal/stage177/a1/score.json" --old181 "$D/causal/stage181/score.json" \
        --inputs "$OUT/out/inputs.txt" --summary "$OUT/rules.txt"
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "$PY" "$D/causal/stage177/verify.py" rules \
        "$OUT/out/v177/score.json" --s154 "$D/causal/stage154/score.json" --summary "$OUT/out/rules177.txt" > /dev/null \
        || echo "stage 177's rules did not run on the rerun report"
    PYTHONPATH=$D:out/regional_pilot_20261028/shim:. "$PY" "$D/causal/stage181/recross.py" rules \
        "$OUT/out/r181/score.json" --training "$D/causal/stage175/training" --summary "$OUT/out/rules181.txt" > /dev/null \
        || echo "stage 181's rules did not run on the rerun report"
else
    echo "a report is missing: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s192.sh done"

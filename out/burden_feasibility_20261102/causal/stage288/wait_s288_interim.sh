#!/bin/bash
# Stage 288 interim watcher, started from memory by submit_s288_interim.sh (causal/stage288/NOTES.md, "Interim read"):
# waits for burden-s288-interim, copies back adni/stage288/interim/score.json, finals.txt and the job's logs (each checked
# for subject IDs) into causal/stage288/interim/, and reads the interim rules (interim288.py) into interim/rules.txt.
# The job counts as gone only when Run:ai's list has no running pod of it for three polls in a row and its log stopped
# growing (wait_s288.sh's rule since 21 Dec 14:56).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage288
INT=$OUT/interim
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
JOB=burden-s288-interim
LOG=$R/adni/logs/stage288_interim.log
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
phase_of() {
    local list row
    list=$(remote "runai training standard list --project nglazman 2>&1")
    grep -q 'Workload' <<< "$list" || { echo Unknown; return; }
    row=$(awk -v n="$1" '$1 == n {print $4, $7}' <<< "$list")
    [ -n "$row" ] || { echo NotFound; return; }
    case "${row#* }" in [1-9]*) echo Running; return ;; esac
    echo "${row%% *}"
}
lost=0
size=
while true; do
    sleep 120
    last=$(remote "tail -n 1 $LOG 2> /dev/null")
    errors=$(remote "cat $LOG $R/adni/stage288/interim/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|did not finish|REFUSED'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"interim scoring DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    now=$(remote "cat $LOG $R/adni/stage288/interim/logs/score.log 2> /dev/null | wc -c")
    grew=0
    [ "${now:-0}" != "$size" ] && grew=1
    size=${now:-0}
    phase=$(phase_of $JOB)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            if [ "$grew" = 1 ]; then lost=0; continue; fi
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running and no new log (poll $lost of 3)"
            [ "$lost" -ge 3 ] && break ;;
        Unknown) ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$INT/logs"
for f in adni/stage288/interim/score.json adni/stage288/interim/finals.txt adni/stage288/interim/logs/score.log \
    adni/logs/stage288_interim.log; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$INT/logs/
    case "$f" in *score.json|*finals.txt) dest=$INT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$INT/score.json" ] && grep -q '"anatomy"' "$INT/score.json"; then
    (cd "$OUT" && PYTHONPATH=.:../stage260:../stage222:../stage251:../..:../../../regional_pilot_20261028/shim:../../../.. \
        "$PY" interim288.py interim/score.json interim/finals.txt --summary interim/rules.txt --json interim/rules.json)
else
    echo "interim/score.json is missing or incomplete: the interim rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s288_interim.sh done"

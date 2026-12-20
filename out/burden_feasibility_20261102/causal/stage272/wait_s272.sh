#!/bin/bash
# Stage 272 watcher, started by submit_s272.sh: waits for the CPU job burden-s272 (done, an error line, or gone), copies
# back the aggregates (checked for subject IDs: score.json, finals.txt, R's validation curves, the job, export and score
# logs) and reads the rules into causal/stage272/rules.txt. Stage 267's wait_s267.sh (its scoring part), adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage272
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Run:ai's phase, read as Running whenever a pod of the job runs: on 19 Dec it reported "Failed" for 11 of stage 267's
# 12 jobs while each one's single pod trained on. The loop also wants a terminal phase three polls in a row.
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage272.log 2> /dev/null")
    errors=$(remote "cat $R/adni/logs/stage272.log $R/adni/stage272/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|^missing|did not finish|REFUSED'")
    made=$(remote "ls $R/adni/stage272/exports_ckpt/*.npz 2> /dev/null | wc -l")
    echo "$(date '+%F %H:%M') ${errors:-0} errors; ${made:-0} of 30 exports: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"stage 272 DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s272)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs" "$OUT/curves"
files=$(remote "cd $R && ls adni/stage272/score.json adni/stage272/finals.txt adni/stage272/curves/R_s*.json \
    adni/logs/stage272.log adni/stage272/logs/*.log 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json|*finals.txt) dest=$OUT/ ;; */curves/*) dest=$OUT/curves/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"anatomy"' "$OUT/score.json"; then
    PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage222:$D/causal/stage251:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score272.py" rules "$OUT/score.json" --finals "$OUT/finals.txt" --curves "$OUT/curves" \
        --summary "$OUT/rules.txt" --json "$OUT/rules.json"
else
    echo "score.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s272.sh done"

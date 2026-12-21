#!/bin/bash
# Watch burden-s290. Copy back score.json, stops.json and the curves (aggregates only). Read the rules on the PC.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage290
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
LOG=$R/adni/stage290/logs/job.log
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Run:ai's phase, read as Running whenever a pod of the job runs (19 Dec: "Failed" shown for running jobs); a terminal
# phase counts only three polls in a row.
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
lost=0
while true; do
    sleep 180
    last=$(remote "tail -n 1 $LOG 2> /dev/null")
    errors=$(remote "cat $LOG $R/adni/stage290/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|holds a subject ID|^missing|did not finish|REFUSED|failed'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:140}")"
    case "$last" in *"stage 290 DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s290)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
set -e
remote "grep -q 'stage 290 DONE' $LOG"
mkdir -p "$OUT/curves"
for name in score.json stops.json curves/A2_s42.json curves/A2_s1.json curves/A2_s2.json curves/R1_s42.json \
    curves/R1_s1.json curves/R1_s2.json curves/A1_s42.json curves/A1_s1.json curves/A1_s2.json; do
    f="$R/adni/stage290/$name"
    digest=$(remote "test -s $f && ! grep -aEq '[0-9]{3}_S_[0-9]{3,5}' $f && sha256sum $f")
    scp -q -o BatchMode=yes "$HOST:$f" "$OUT/$name"
    test "${digest%% *}" = "$(sha256sum "$OUT/$name" | cut -d' ' -f1)"
done
PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage222:$D/causal/stage251:$D:out/regional_pilot_20261028/shim:. \
    "$PY" "$OUT/score290.py" rules "$OUT/score.json" --summary "$OUT/rules.txt" --json "$OUT/rules.json"
echo "$(date '+%F %H:%M') wait_s290.sh done"

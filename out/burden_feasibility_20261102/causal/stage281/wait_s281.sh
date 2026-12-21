#!/bin/bash
# Stage 281 watcher, started by submit_s281.sh: waits for the CPU job burden-s281 (done, an error line, a failed exit,
# or gone), copies back the aggregates (checked for subject IDs: score.json, the job's and the scorer's logs, the exits)
# and reads the rules into causal/stage281/rules.txt (rules.json, features.png and its CSV twin). Stage 272's
# wait_s272.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage281
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
# Run:ai's phase, read as Running whenever a pod of the job runs (on 19 Dec it reported "Failed" for running jobs). The
# loop also wants a terminal phase three polls in a row.
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/adni/logs/stage281.log 2> /dev/null")
    step=$(remote "grep -a -E '^(freesurfer|clinical)' $R/adni/stage281/logs/score.log 2> /dev/null | tail -n 1")
    errors=$(remote "cat $R/adni/logs/stage281.log $R/adni/stage281/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|^missing|did not finish|REFUSED'")
    failed=$(remote "grep -a -c -v -E ' exit 0$' $R/adni/stage281/logs/exits.txt 2> /dev/null")
    echo "$(date '+%F %H:%M') ${errors:-0} errors, ${failed:-0} failed exits; $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${step:0:100}")"
    case "$last" in *"stage 281 DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ "${failed:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s281)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs"
files=$(remote "cd $R && ls adni/stage281/score.json adni/logs/stage281.log adni/stage281/logs/*.log \
    adni/stage281/logs/exits.txt 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"clinical"' "$OUT/score.json" && grep -q "stage 281 DONE" "$OUT/logs/stage281.log"; then
    PYTHONPATH=$OUT:$D/causal/stage260:$D/causal/stage251:$D/causal/stage187:$D/causal/stage208:$D:out/regional_pilot_20261028/shim:. \
        "$PY" "$OUT/score281.py" rules "$OUT/score.json" --sim "$OUT/sim.json" --refs "$D/causal" \
        --summary "$OUT/rules.txt" --json "$OUT/rules.json" --figure "$OUT/features.png"
else
    echo "score.json is missing or incomplete, or the job did not finish: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s281.sh done"

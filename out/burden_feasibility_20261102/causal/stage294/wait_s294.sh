#!/bin/bash
# Stage 294 watcher, started by submit_s294.sh: waits for the CPU job burden-s294 (done, an error line, a failed exit,
# or gone), copies back the aggregates (score.json and the logs, checked for subject IDs) and reads the rules into
# causal/stage294/rules.txt (rules.json, labels.png and its CSV twin). Stage 289's wait_s289.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage294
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
    last=$(remote "tail -n 1 $R/adni/logs/stage294.log 2> /dev/null")
    step=$(remote "grep -a -E '^(codes|parts|freesurfer|clinical|SCORE)' $R/adni/stage294/logs/score.log 2> /dev/null | tail -n 1")
    errors=$(remote "cat $R/adni/logs/stage294.log $R/adni/stage294/logs/score.log 2> /dev/null \
        | grep -a -c -E 'Traceback|^missing|did not finish|REFUSED'")
    failed=$(remote "grep -a -c -v -E ' exit 0$' $R/adni/stage294/logs/exits.txt 2> /dev/null")
    echo "$(date '+%F %H:%M') ${errors:-0} errors, ${failed:-0} failed exits; $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${step:0:140}")"
    case "$last" in *"stage 294 DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ "${failed:-0}" -gt 0 ] && break
    phase=$(phase_of burden-s294)
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs"
files=$(remote "cd $R && ls adni/stage294/score.json adni/logs/stage294.log adni/stage294/logs/*.log \
    adni/stage294/logs/exits.txt 2> /dev/null")
for f in $files; do
    n=$(remote "test -f $R/$f && { grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *score.json) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/score.json" ] && grep -q '"clinical"' "$OUT/score.json" && grep -q "stage 294 DONE" "$OUT/logs/stage294.log"; then
    PYTHONPATH=$OUT:$D/causal/stage281:$D/causal/stage260:$D/causal/stage251:$D/causal/stage187:$D/causal/stage208:$D:out/regional_pilot_20261028/shim:.:$D/causal/stage222 \
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONWARNINGS=ignore "$PY" "$OUT/score294.py" rules \
        --score "$OUT/score.json" --sim "$OUT/sim.json" --refs "$D/causal/stage281/score.json" --out "$OUT"
else
    echo "score.json is missing or incomplete, or the job did not finish: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s294.sh done"

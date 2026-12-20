#!/bin/bash
# Stage 273 check P watcher, started by submit_s273_pairs.sh: polls burden-s273-pairs until it is done, reports an error
# or has no pod running three polls in a row (stage 273's phase_of: a running pod counts as running whatever the
# phase says), copies back the aggregates (each checked for subject IDs) and reads the rules into
# causal/stage273/pairs.txt and pairs_rules.json. Stage 262's wait_s262_b.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage273
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
JOB=burden-s273-pairs
LOG=adni/logs/stage273_pairs.log
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
phase_of() {
    local out
    out=$(remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{p=\$2} /Running Pods:/{r=\$3} /workload not found/{p=\"NotFound\"} END{print p, r}'")
    case "${out#* }" in [1-9]*) echo Running ;; *) echo "${out%% *}" ;; esac
}
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null") || { echo "$(date '+%F %H:%M') no connection; retrying"; continue; }
    errors=$(remote "cat $R/$LOG 2> /dev/null | grep -c -E 'Traceback|holds a subject ID|did not finish|refused|SystemExit'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:100}")"
    case "$last" in *"stage 273 check P DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] 2> /dev/null && break
    phase=$(phase_of "$JOB")
    case "$phase" in
        Succeeded|Failed|Completed|Error|NotFound)
            lost=$((lost + 1))
            echo "$(date '+%F %H:%M') Run:ai: $phase with no pod running (poll $lost of 3)"
            [ "$lost" -ge 3 ] && { sleep 60; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs"
for f in adni/stage273/pairs.json $LOG adni/stage273/logs/pairs.log; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    case "$f" in *pairs.json) dest=$OUT/ ;; *) dest=$OUT/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/pairs.json" ]; then
    PYTHONPATH=$OUT:$D/causal/stage222:. OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore "$PY" "$OUT/pairs273.py" read "$OUT/pairs.json" \
        --score "$OUT/score.json" --bank "$D/causal/stage262/bank.json" --summary "$OUT/pairs.txt" --json "$OUT/pairs_rules.json"
else
    echo "pairs.json is missing: check P is not read"
fi
echo "$(date '+%F %H:%M') wait_s273_pairs.sh done"

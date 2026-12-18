#!/bin/bash
# Stage 260 part S watcher, started by submit_s260.sh s: polls burden-s260-s until it is done, fails or is gone (three
# "not found" in a row), copies back the aggregates (checked for subject IDs) and reads the rules into
# causal/stage260/rules_s.txt. Stage 251's wait_s251.sh (its scoring half), adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage260
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
JOB=burden-s260-s
LOG=adni/logs/stage260_s.log
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
lost=0
while true; do
    sleep 120
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null") || { echo "$(date '+%F %H:%M') no connection; retrying"; continue; }
    errors=$(remote "cat $R/$LOG $R/adni/stage260/logs/seeds.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID|did not finish|SystemExit'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *"part S DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] 2> /dev/null && break
    phase=$(phase_of "$JOB")
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) lost=$((lost + 1)); [ "$lost" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs"
for f in adni/stage260/seeds.json $LOG adni/stage260/logs/seeds.log; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    dest=$OUT/logs/
    case "$f" in *seeds.json) dest=$OUT/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/seeds.json" ] && grep -q '"agreement"' "$OUT/seeds.json"; then
    PYTHONPATH=$OUT:$D/causal/stage222:. "$PY" "$OUT/seeds260.py" rules "$OUT/seeds.json" \
        --summary "$OUT/rules_s.txt" --json "$OUT/rules_s.json"
else
    echo "seeds.json is missing or incomplete: the rules are not read"
fi
echo "$(date '+%F %H:%M') wait_s260_s.sh done"

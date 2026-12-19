#!/bin/bash
# Stage 262 check D watcher, started by submit_s262_d.sh: polls burden-s262-d until it is done, fails or is gone (three "not found"
# in a row), copies back the aggregates (each checked for subject IDs) and reads the rules into
# causal/stage262/dupcheck.txt. wait_s262.sh, adapted.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
REPO=/nfs/home/nglazman/crl-2/multiview-crl
R=$REPO/$D
OUT=$D/causal/stage262
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
JOB=burden-s262-d
LOG=adni/logs/stage262_d.log
remote() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$@"; }
phase_of() {
    remote "runai training standard describe $1 --project nglazman 2>&1 \
        | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'"
}
lost=0
while true; do
    sleep 180
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null") || { echo "$(date '+%F %H:%M') no connection; retrying"; continue; }
    errors=$(remote "cat $R/$LOG $R/adni/stage262/logs/dupcheck.log 2> /dev/null \
        | grep -c -E 'Traceback|holds a subject ID|did not finish|refused|RuntimeError|SystemExit'")
    echo "$(date '+%F %H:%M') ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:100}")"
    case "$last" in *"stage 262 check D DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] 2> /dev/null && break
    phase=$(phase_of "$JOB")
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date '+%F %H:%M') Run:ai: $phase"; sleep 60; break ;;
        NotFound) lost=$((lost + 1)); [ "$lost" -ge 3 ] && { echo "$(date '+%F %H:%M') not found 3 times"; break; } ;;
        *) lost=0 ;;
    esac
done
mkdir -p "$OUT/logs"
for f in adni/stage262/dupcheck.json $LOG adni/stage262/logs/dupcheck.log; do
    n=$(remote "test -f $R/$f && { grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f || true; } || echo missing")
    case "$f" in *dupcheck.json) dest=$OUT/ ;; *) dest=$OUT/logs/ ;; esac
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
if [ -f "$OUT/dupcheck.json" ]; then
    PYTHONPATH=$OUT:$D/causal/stage244:. "$PY" "$OUT/dupcheck262.py" read "$OUT/dupcheck.json" --summary "$OUT/dupcheck.txt"
else
    echo "dupcheck.json is missing: check D is not read"
fi
echo "$(date '+%F %H:%M') wait_s262_d.sh done"

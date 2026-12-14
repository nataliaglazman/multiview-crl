#!/bin/bash
# Stage 182: waits for burden-s182 (polls every minute) until its log says DONE, shows a traceback or a missing input,
# nothing changes for QUIET minutes (default 30), or Run:ai says the job ended or is gone (stage 150's guard); then
# copies back score.json and the two logs, each first checked on the cluster for anything shaped like an ADNI subject
# ID, and reads the rules. Stage 143's wait_s143.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage182
LOG=adni/logs/stage182.log
QUIET=${QUIET:-30}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
gone=0
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage182/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing'")
    fresh=$(remote "find $R/$LOG $R/adni/stage182 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    phase=$(remote "runai training standard describe burden-s182 --project nglazman \
        2>&1 | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'")
    # describe can answer "workload not found" for a moment right after the submission, so only three in a row count
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date +%H:%M) Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date +%H:%M) Run:ai: not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
    sleep 60
done
mkdir -p "$OUT/logs"
for f in "adni/stage182/score.json" "$LOG" "adni/stage182/logs/score.log"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/
    [ "${f##*/}" = score.log ] && dest=$OUT/logs/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
[ -f "$OUT/score.json" ] && PYTHONPATH=$OUT /home/ng24/miniconda3/envs/monai_env/bin/python "$OUT/ica_stability.py" \
    rules "$OUT/score.json" --sim "$OUT/sim.json" --summary "$OUT/rules.txt"

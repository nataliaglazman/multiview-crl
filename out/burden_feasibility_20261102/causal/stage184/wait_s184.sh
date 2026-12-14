#!/bin/bash
# Stage 184: waits for burden-s184 (polls every minute) until its log says DONE, shows a traceback or a missing input,
# nothing changes for QUIET minutes (default 30), or Run:ai says the job ended or is gone (three answers in a row);
# then copies back adni.json and the two logs, each first checked on the cluster for anything shaped like an ADNI
# subject ID, and reads the rules with the PC's sim.json and synthetic.json. Stage 182's wait_s182.sh.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
OUT=$D/causal/stage184
LOG=adni/logs/stage184.log
QUIET=${QUIET:-30}
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
gone=0
while true; do
    last=$(remote "tail -n 1 $R/$LOG 2> /dev/null")
    errors=$(remote "cat $R/$LOG $R/adni/stage184/logs/*.log 2> /dev/null | grep -c -E 'Traceback|^missing|holds a subject ID'")
    fresh=$(remote "find $R/$LOG $R/adni/stage184 -type f -mmin -$QUIET 2> /dev/null | head -1")
    echo "$(date +%H:%M) ${errors:-0} errors: $(grep -vE '[0-9]{3}_S_[0-9]{3,5}' <<< "${last:0:90}")"
    case "$last" in *" DONE"*) break ;; esac
    [ "${errors:-0}" -gt 0 ] && break
    [ -n "$last" ] && [ -z "$fresh" ] && break
    phase=$(remote "runai training standard describe burden-s184 --project nglazman \
        2>&1 | awk '/^Phase:/{print \$2} /workload not found/{print \"NotFound\"}'")
    case "$phase" in
        Succeeded|Failed|Completed|Error) echo "$(date +%H:%M) Run:ai: $phase"; sleep 60; break ;;
        NotFound) gone=$((gone + 1)); [ "$gone" -ge 3 ] && { echo "$(date +%H:%M) Run:ai: not found 3 times"; break; } ;;
        *) gone=0 ;;
    esac
    sleep 60
done
mkdir -p "$OUT/logs"
for f in "adni/stage184/adni.json" "$LOG" "adni/stage184/logs/adni.log"; do
    n=$(remote "grep -c -E '[0-9]{3}_S_[0-9]{3,5}' $R/$f")
    dest=$OUT/
    [ "${f##*/}" = adni.log ] && dest=$OUT/logs/
    if [ "$n" = 0 ]; then scp -q -o BatchMode=yes "$HOST:$R/$f" "$dest" && echo "copied $f";
    else echo "not copied ($n lines shaped like a subject ID, or missing): $f"; fi
done
remote "tail -n 5 $R/$LOG" | grep -vE '[0-9]{3}_S_[0-9]{3,5}'
[ -f "$OUT/adni.json" ] && PYTHONPATH=$OUT /home/ng24/miniconda3/envs/monai_env/bin/python "$OUT/seed_stability.py" \
    rules --sim "$OUT/sim.json" --synthetic "$OUT/synthetic.json" --adni "$OUT/adni.json" --summary "$OUT/rules.txt"

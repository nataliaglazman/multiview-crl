#!/bin/bash
# Stage 166: waits (polling every 10 minutes) until the five GEO16 runs log DONE on the cluster, then copies them and
# their logs into runs/ and logs/ and the job logs into causal/stage166/logs/, then exports on the PC each run's blocks
# on the 1,000 test subjects: trained, its floor (untrained, pools calibrated) and trained moved by stage 165's held-out
# shifts (tag 2), into causal/stage166/exports/. Stops early on a traceback or when no run log changed for QUIET
# minutes (default 90); Run:ai's phase is only printed. Scoring (S166, T166) is a separate step.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage166
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
P=ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_20k_a100
SEEDS="166 167 168 169 170"
QUIET=${QUIET:-90}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
mkdir -p "$S/logs" "$S/exports"
remote() { ssh -o BatchMode=yes "$HOST" "$@"; }
names() { for s in $SEEDS; do echo "${P}_s$s"; done; }
while true; do
    done_n=$(remote "cd $R/logs && for n in $(names | tr '\n' ' '); do tail -1 \$n.log 2> /dev/null; echo; done" \
        | grep -cx DONE)
    errors=$(remote "cat $R/logs/${P}_s*.log 2> /dev/null | grep -c Traceback")
    started=$(remote "ls $R/logs/${P}_s*.log 2> /dev/null | wc -l")
    fresh=$(remote "find $R/logs -name '${P}_s*.log' -mmin -$QUIET 2> /dev/null | head -1")
    phases=$(for s in $SEEDS; do remote "runai training standard describe burden-s166-s$s --project nglazman 2> /dev/null \
        | awk '/^Phase:/{print \$2}'"; done | tr '\n' ' ')
    step=$(remote "grep -h '^step' $R/logs/${P}_s166.log 2> /dev/null | tail -1 | cut -c1-70")
    echo "$(date +%H:%M) $done_n of 5 DONE; ${errors:-0} tracebacks; ${started:-0} started; phases ${phases:-?}; s166: ${step:-no step yet}"
    [ "$done_n" = 5 ] && break
    [ "${errors:-0}" -gt 0 ] && { echo "a run raised a traceback"; break; }
    [ "${started:-0}" -gt 0 ] && [ -z "$fresh" ] && { echo "no run log changed for $QUIET minutes"; break; }
    sleep 600
done
for n in $(names); do
    if remote "grep -qx DONE $R/logs/$n.log"; then
        [ -e "$D/runs/$n" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/"
    else
        echo "$n did not finish"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
for s in $SEEDS; do scp -q -o BatchMode=yes "$HOST:$R/logs/stage166_s$s.log" "$S/logs/" 2> /dev/null; done
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
for s in $SEEDS; do
    run=$D/runs/${P}_s$s
    [ -f "$run/model.pt" ] || continue
    for args in "" "--untrained" "--shift-tag 2"; do
        tag=$(echo "$args" | tr -d ' -')
        out=$S/exports/geo16_s${s}_${tag:-trained}.npz
        [ -f "$out" ] || nice -n 10 $PY $S/parcel_warm.py export "$run" "$out" $args 2>&1 | tail -1
    done
done
echo "$(date +%H:%M) exports: $(ls $S/exports/*.npz 2> /dev/null | wc -l) of 15"

#!/bin/bash
# Stage 171 (rules in causal/stage171/NOTES.md, written 9 Dec 23:06, amended 10 Dec 05:51 and 12:34, before any run):
# waits (polling every 10 minutes, up to 96 hours) until the five untied runs (seeds 166-170) log DONE on the cluster;
# stops early on a traceback or when a started, unfinished run's log has not changed for QUIET minutes (default 90).
# Then copies the finished runs and their logs into runs/ and logs/ (each run under a temporary name, then moved) and
# the job logs into causal/stage171/logs/, exports on the PC four sets of blocks per run on the 1,000 test subjects
# (trained at 40,000, trained at 20,000, the floor, trained moved by stage 165's tag-2 shifts) into
# causal/stage171/exports/, waits for the reference (stage 172's B80 exports at 40,000 and the floor, from
# early_b80.sh or stage 172's wait.sh), and, once no other heavy scoring runs, scores (score.json) and reads the rules
# (rules.txt).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage171
REF=$D/causal/stage172/exports
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
SEEDS="166 167 168 169 170"
QUIET=${QUIET:-90}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
GEO=$D/causal/stage151/parcels.npz
P=ssl_geo16pb_untied_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
mkdir -p "$S/logs" "$S/exports"
names() { for s in $SEEDS; do echo "${P}_s$s"; done; }
probe() {  # per run: name, state (waiting, running, done), minutes since its log changed, tracebacks in it
    ssh -o BatchMode=yes "$HOST" "bash -s -- $R $(names | tr '\n' ' ')" <<'EOF'
R=$1; shift
now=$(date +%s)
for n in "$@"; do
    f=$R/logs/$n.log
    if [ ! -f "$f" ]; then echo "$n waiting 0 0"; continue; fi
    age=$(( (now - $(stat -c %Y "$f")) / 60 ))
    tb=$(grep -c Traceback "$f")
    if [ "$(tail -1 "$f")" = DONE ]; then echo "$n done $age $tb"; else echo "$n running $age $tb"; fi
done
EOF
}
for poll in $(seq 1 576); do
    state=$(probe) || { echo "$(date +%H:%M) the cluster did not answer"; sleep 600; continue; }
    done_n=$(awk '$2 == "done"' <<< "$state" | wc -l)
    running=$(awk '$2 == "running"' <<< "$state" | wc -l)
    errors=$(awk '{s += $4} END {print s + 0}' <<< "$state")
    stale=$(awk -v q="$QUIET" '$2 == "running" && $3 > q {print $1}' <<< "$state")
    step=$(ssh -o BatchMode=yes $HOST "grep -h '^step' $R/logs/${P}_s166.log 2> /dev/null | tail -1 | cut -c1-60")
    echo "$(date +%H:%M) $done_n of 5 done, $running running, $((5 - done_n - running)) not started; $errors tracebacks | s166: $step"
    [ "$done_n" = 5 ] && break
    [ "$errors" -gt 0 ] && { echo "a run raised a traceback:"; awk '$4 > 0 {print $1}' <<< "$state"; break; }
    [ -n "$stale" ] && { echo "no change for $QUIET minutes in: $stale"; break; }
    sleep 600
done
for n in $(names); do
    if ssh -o BatchMode=yes $HOST "grep -qx DONE $R/logs/$n.log"; then
        if [ ! -e "$D/runs/$n" ]; then
            rm -rf "$D/runs/.part_$n"
            scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/.part_$n" && mv "$D/runs/.part_$n" "$D/runs/$n" \
                || { echo "copying $n failed"; rm -rf "$D/runs/.part_$n"; }
        fi
    else
        echo "$n did not finish"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
for s in $SEEDS; do scp -q -o BatchMode=yes "$HOST:$R/logs/stage171_untied_s$s.log" "$S/logs/" 2> /dev/null; done
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
for s in $SEEDS; do
    run=$D/runs/${P}_s$s
    [ -f "$run/model.pt" ] && grep -qx DONE "$D/logs/${P}_s$s.log" || continue
    for kind in trained at20000 untrained shifttag2; do
        case $kind in
            trained) args=() ;;
            at20000) args=(--checkpoint model_20000.pt) ;;
            untrained) args=(--untrained) ;;
            shifttag2) args=(--shift-tag 2) ;;
        esac
        out=$S/exports/untied_s${s}_$kind.npz
        [ -f "$out" ] || nice -n 10 $PY $S/parcel_warm.py export "$run" "$out" "${args[@]}" --parcels $GEO 2>&1 | tail -1
    done
done
n=$(ls $S/exports/untied_s*.npz 2> /dev/null | wc -l)
echo "$(date +%H:%M) exports: $n of 20"
[ "$n" = 20 ] || exit 1
for wait_ref in $(seq 1 288); do
    have=0
    for s in $SEEDS; do for k in at40000 untrained; do [ -f "$REF/b80_s${s}_$k.npz" ] && have=$((have + 1)); done; done
    [ "$have" = 10 ] && break
    echo "$(date +%H:%M) the reference: $have of 10 B80 exports (stage 172's early_b80.sh or wait.sh writes them); waiting"
    sleep 600
done
[ "$have" = 10 ] || { echo "the reference never arrived"; exit 1; }
sleep 120  # an export in progress finishes writing
while pgrep -f 'score\.py score|early_b80\.py|nonlinear_complete\.py|style_audit\.py|causal_bundle\.py|tabular_benchmark' > /dev/null; do
    echo "$(date +%H:%M) another heavy scoring is running on the PC; waiting"
    sleep 600
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date +%H:%M) scoring"
nice -n 10 $PY $S/score.py score $S/score.json $S/exports --jobs 6 || { echo "scoring failed"; exit 1; }
$PY $S/score.py rules $S/score.json --summary $S/rules.txt > /dev/null || { echo "the rules step failed"; exit 1; }
echo "$(date +%H:%M) scored: $S/score.json, rules: $S/rules.txt"

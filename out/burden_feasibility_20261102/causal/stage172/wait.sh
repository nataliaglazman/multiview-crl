#!/bin/bash
# Stage 172 (rules in HANDOFF section 6, written 10 Dec 05:51): waits (polling every 10 minutes, up to 96 hours) until
# the ten runs (arms b80 and d80, seeds 166-170) log DONE on the cluster; stops early on a traceback or when a started,
# unfinished run's log has not changed for QUIET minutes (default 90). Then copies the finished runs and their logs into
# runs/ and logs/ and the job logs into causal/stage172/logs/, exports on the PC four sets of blocks per run on the
# 1,000 test subjects (trained at 80,000, trained at 40,000, the floor, trained moved by stage 165's tag-2 shifts) into
# causal/stage172/exports/, and, once all 40 exist and no other heavy scoring runs, scores (score.json) and reads the
# rules (rules.txt).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage172
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
SEEDS="166 167 168 169 170"
QUIET=${QUIET:-90}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
GEO=$D/causal/stage151/parcels.npz
mkdir -p "$S/logs" "$S/exports"
prefix() { case $1 in b80) echo ssl_geo16pb_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100 ;;
                      d80) echo ssl_geo16pb_resdense_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100 ;; esac; }
names() { for arm in b80 d80; do for s in $SEEDS; do echo "$(prefix $arm)_s$s"; done; done; }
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
    steps=""
    for arm in b80 d80; do
        steps+=" | $arm s166: $(ssh -o BatchMode=yes $HOST "grep -h '^step' $R/logs/$(prefix $arm)_s166.log 2> /dev/null | tail -1 | cut -c1-60")"
    done
    echo "$(date +%H:%M) $done_n of 10 done, $running running, $((10 - done_n - running)) not started; $errors tracebacks$steps"
    [ "$done_n" = 10 ] && break
    [ "$errors" -gt 0 ] && { echo "a run raised a traceback:"; awk '$4 > 0 {print $1}' <<< "$state"; break; }
    [ -n "$stale" ] && { echo "no change for $QUIET minutes in: $stale"; break; }
    sleep 600
done
for n in $(names); do
    if ssh -o BatchMode=yes $HOST "grep -qx DONE $R/logs/$n.log"; then
        [ -e "$D/runs/$n" ] || scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/"
    else
        echo "$n did not finish"
    fi
    scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/" 2> /dev/null
done
for arm in b80 d80; do
    for s in $SEEDS; do scp -q -o BatchMode=yes "$HOST:$R/logs/stage172_${arm}_s$s.log" "$S/logs/" 2> /dev/null; done
done
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
for arm in b80 d80; do
    for s in $SEEDS; do
        run=$D/runs/$(prefix $arm)_s$s
        [ -f "$run/model.pt" ] && grep -qx DONE "$D/logs/$(prefix $arm)_s$s.log" || continue
        for kind in trained at40000 untrained shifttag2; do
            case $kind in
                trained) args=() ;;
                at40000) args=(--checkpoint model_40000.pt) ;;
                untrained) args=(--untrained) ;;
                shifttag2) args=(--shift-tag 2) ;;
            esac
            out=$S/exports/${arm}_s${s}_$kind.npz
            [ -f "$out" ] || nice -n 10 $PY $S/parcel_warm.py export "$run" "$out" "${args[@]}" --parcels $GEO 2>&1 | tail -1
        done
    done
done
n=$(ls $S/exports/*.npz 2> /dev/null | wc -l)
echo "$(date +%H:%M) exports: $n of 40"
[ "$n" = 40 ] || exit 1
while pgrep -f 'score\.py score|nonlinear_complete\.py|style_audit\.py|causal_bundle\.py|tabular_benchmark' > /dev/null; do
    echo "$(date +%H:%M) another heavy scoring is running on the PC; waiting"
    sleep 600
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date +%H:%M) scoring"
nice -n 10 $PY $S/score.py score $S/score.json $S/exports --jobs 6 || { echo "scoring failed"; exit 1; }
$PY $S/score.py rules $S/score.json --summary $S/rules.txt > /dev/null || { echo "the rules step failed"; exit 1; }
echo "$(date +%H:%M) scored: $S/score.json, rules: $S/rules.txt"

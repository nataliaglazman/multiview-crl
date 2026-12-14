#!/bin/bash
# Stage 172, an early read of arm B80 (the user's OK, 10 Dec: export B80's runs as they finish; rules unchanged, HANDOFF
# section 6, written 10 Dec 05:51). Polls the cluster every 10 minutes (up to 30 hours) until B80's five runs log DONE.
# Each finished run is copied back as wait.sh copies it (under a temporary name, then moved, so wait.sh never meets a
# partial run) and exported on the PC as wait.sh exports it (trained, at40000, untrained, shifttag2). Once all 20 B80
# exports exist and no other heavy scoring runs, early_b80.py scores B80 alone (score_b80.json, early_b80.txt).
# wait.sh, still watching all ten runs, skips the runs and exports already here. Stops on a traceback in a B80 log.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage172
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
SEEDS="166 167 168 169 170"
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
GEO=$D/causal/stage151/parcels.npz
P=ssl_geo16pb_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100
mkdir -p "$S/logs" "$S/exports"
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
exported() { local k; for k in trained at40000 untrained shifttag2; do [ -f "$S/exports/b80_s$1_$k.npz" ] || return 1; done; }
for poll in $(seq 1 180); do
    ready=0
    for s in $SEEDS; do
        n=${P}_s$s
        run=$D/runs/$n
        if exported "$s"; then ready=$((ready + 1)); continue; fi
        if [ ! -f "$run/model.pt" ]; then
            state=$(ssh -o BatchMode=yes $HOST "f=$R/logs/$n.log; [ -f \$f ] || { echo waiting; exit; }; \
                grep -q Traceback \$f && echo traceback || { [ \"\$(tail -1 \$f)\" = DONE ] && echo done || echo running; }") \
                || { echo "$(date +%H:%M) the cluster did not answer"; continue; }
            [ "$state" = traceback ] && { echo "$(date +%H:%M) $n raised a traceback: stop"; exit 1; }
            [ "$state" = done ] || continue
            rm -rf "$D/runs/.part_$n"
            scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/.part_$n" && mv "$D/runs/.part_$n" "$run" \
                || { echo "$(date +%H:%M) copying $n failed"; rm -rf "$D/runs/.part_$n"; continue; }
            scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/"
            scp -q -o BatchMode=yes "$HOST:$R/logs/stage172_b80_s$s.log" "$S/logs/" 2> /dev/null
            echo "$(date +%H:%M) copied $n"
        fi
        grep -qx DONE "$D/logs/$n.log" || { echo "$(date +%H:%M) $n has no DONE in its copied log"; continue; }
        for kind in trained at40000 untrained shifttag2; do
            case $kind in
                trained) args=() ;;
                at40000) args=(--checkpoint model_40000.pt) ;;
                untrained) args=(--untrained) ;;
                shifttag2) args=(--shift-tag 2) ;;
            esac
            out=$S/exports/b80_s${s}_$kind.npz
            [ -f "$out" ] || nice -n 10 $PY $S/parcel_warm.py export "$run" "$out" "${args[@]}" --parcels $GEO 2>&1 | tail -1
        done
        exported "$s" && ready=$((ready + 1))
    done
    echo "$(date +%H:%M) B80: $ready of 5 runs exported"
    [ "$ready" = 5 ] && break
    sleep 600
done
[ "$ready" = 5 ] || { echo "B80 did not finish within the watch"; exit 1; }
while pgrep -f 'score\.py score|nonlinear_complete\.py|style_audit\.py|causal_bundle\.py|tabular_benchmark' > /dev/null; do
    echo "$(date +%H:%M) another heavy scoring is running on the PC; waiting"
    sleep 600
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date +%H:%M) scoring B80"
nice -n 10 $PY $S/early_b80.py $S/score_b80.json $S/exports --text $S/early_b80.txt --jobs 6 > /dev/null \
    || { echo "scoring B80 failed"; exit 1; }
echo "$(date +%H:%M) B80 scored: $S/score_b80.json, read: $S/early_b80.txt"

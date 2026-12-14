#!/bin/bash
# Stage 172, a described check of D80 seed 166 (the user's OK, 10 Dec 18:52; rules unchanged). Polls the cluster every
# 5 minutes (up to 6 hours) until the run logs DONE, then:
#  - copies it back as wait.sh would (under a temporary name, then moved), with its logs;
#  - exports its four sets on the PC as wait.sh would (trained, at40000, untrained, shifttag2);
#  - waits up to 2 hours for B80 seed 166's exports (early_b80.sh writes them) and for no other heavy scoring;
#  - reads seed 166 with d80_s166_score.py (score.py's reads; d80_s166.json, d80_s166.txt).
# wait.sh and early_b80.sh skip what is already here. Stops on a traceback.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage172
HOST=aicheadnode
R=/nfs/home/nglazman/crl-2/multiview-crl/$D
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
GEO=$D/causal/stage151/parcels.npz
n=ssl_geo16pb_resdense_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100_s166
run=$D/runs/$n
mkdir -p "$S/logs" "$S/exports"
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
for poll in $(seq 1 72); do
    [ -f "$run/model.pt" ] && break
    state=$(ssh -o BatchMode=yes $HOST "f=$R/logs/$n.log; grep -q Traceback \$f && echo traceback || \
        { [ \"\$(tail -1 \$f)\" = DONE ] && echo done || echo running; }") || state=unreachable
    [ "$state" = traceback ] && { echo "$(date +%H:%M) $n raised a traceback: stop"; exit 1; }
    if [ "$state" = done ]; then
        rm -rf "$D/runs/.part_$n"
        scp -rq -o BatchMode=yes "$HOST:$R/runs/$n" "$D/runs/.part_$n" && mv "$D/runs/.part_$n" "$run" \
            || { echo "$(date +%H:%M) copying failed"; rm -rf "$D/runs/.part_$n"; sleep 300; continue; }
        scp -q -o BatchMode=yes "$HOST:$R/logs/$n.log" "$D/logs/"
        scp -q -o BatchMode=yes "$HOST:$R/logs/stage172_d80_s166.log" "$S/logs/" 2> /dev/null
        echo "$(date +%H:%M) copied $n"
        break
    fi
    echo "$(date +%H:%M) D80 seed 166: $state"
    sleep 300
done
[ -f "$run/model.pt" ] || { echo "D80 seed 166 did not finish within the watch"; exit 1; }
grep -qx DONE "$D/logs/$n.log" || { echo "the copied log has no DONE"; exit 1; }
for kind in trained at40000 untrained shifttag2; do
    case $kind in
        trained) args=() ;;
        at40000) args=(--checkpoint model_40000.pt) ;;
        untrained) args=(--untrained) ;;
        shifttag2) args=(--shift-tag 2) ;;
    esac
    out=$S/exports/d80_s166_$kind.npz
    [ -f "$out" ] || nice -n 10 $PY $S/parcel_warm.py export "$run" "$out" "${args[@]}" --parcels $GEO 2>&1 | tail -1
done
for w in $(seq 1 24); do
    have=$(ls $S/exports/b80_s166_{trained,at40000,untrained,shifttag2}.npz 2> /dev/null | wc -l)
    [ "$have" = 4 ] && break
    echo "$(date +%H:%M) B80 seed 166's exports: $have of 4; waiting"
    sleep 300
done
sleep 60  # an export in progress finishes writing
while pgrep -f 'score\.py score|early_b80\.py|nonlinear_complete\.py|style_audit\.py|causal_bundle\.py|tabular_benchmark' > /dev/null; do
    echo "$(date +%H:%M) another heavy scoring is running on the PC; waiting"
    sleep 300
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date +%H:%M) scoring seed 166"
nice -n 10 $PY $S/d80_s166_score.py score $S/d80_s166.json $S/exports --text $S/d80_s166.txt --jobs 6 > /dev/null \
    || { echo "scoring failed"; exit 1; }
echo "$(date +%H:%M) seed 166 read: $S/d80_s166.txt"

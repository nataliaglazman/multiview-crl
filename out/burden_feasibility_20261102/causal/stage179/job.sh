#!/bin/bash
# Stage 179 inside one Run:ai A100 (rules in causal/stage179/NOTES.md, written 10 Dec 20:38, amended 11 Dec 08:03;
# copied to out/burden_feasibility_20261102/stage179/job.sh on the cluster, beside parcel_warm.py): one ADNI seed of
# D80's settings on stage 131's 2 mm bank and stage 156's GEO16 (--real --parcel-batches --readout dense, stage 131's
# flags), 40,000 steps, records every 2,000, the step-20,000 model kept, through runai_warm.sh (a finished run is left
# alone; an unfinished one restarts from step 0). Then its three exports on the cluster (trained, at20000, untrained:
# every bank subject's blocks per split), which stay there.
#   bash out/burden_feasibility_20261102/stage179/job.sh SEED
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
seed=$1
P=adni_n4_96_geo16pb_resdense_40k_a100
E=$A/stage179/exports
mkdir -p "$E"
echo "$(date '+%F %T') stage 179 job on $(hostname): seed $seed"
WARM=stage179/parcel_warm.py THREADS=8 bash $D/runai_warm.sh "${P}_s$seed" $A/bank_n4_96 40000 2000 \
    --seed "$seed" --parcels $A/stage156/work/parcels.npz --key GEO16 --real --t1key t1 --jitter 3 --rotate 3 \
    --keep-step 20000 --parcel-batches --readout dense
last=$(tail -1 "$D/logs/${P}_s$seed.log")
echo "seed $seed: $last"
[ "$last" = DONE ] || exit 1
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=8
for kind in trained at20000 untrained; do
    case $kind in
        trained) args=() ;;
        at20000) args=(--checkpoint model_20000.pt) ;;
        untrained) args=(--untrained) ;;
    esac
    out=$E/s${seed}_$kind.npz
    [ -f "$out" ] || python $D/stage179/parcel_warm.py export "$D/runs/${P}_s$seed" "$out" "${args[@]}" --device cuda 2>&1 \
        | tail -1 | cut -c1-200
done
echo "$(date '+%F %T') stage 179 job done: $(ls $E/s${seed}_*.npz | wc -l) exports"

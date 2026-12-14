#!/bin/bash
# Stage 167 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage167/job.sh on the cluster, beside
# parcel_warm.py and geo_parcels151.npz, with stage145/crop_warm.py as its sibling; rules in HANDOFF section 6,
# written 9 Dec about 10:40, before any run): GEO16 parcel training at one seed and one arm, 40,000 steps, records every
# 2,000, the step-20,000 model kept, through runai_warm.sh (a finished run is left alone; an unfinished one restarts
# from step 0, as runai_warm.sh does).
#   bash out/burden_feasibility_20261102/stage167/job.sh ARM SEED     (ARM: a = long, b = parcel batches)
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
arm=$1
seed=$2
case $arm in
    a) P=ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100; extra=() ;;
    b) P=ssl_geo16pb_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100; extra=(--parcel-batches) ;;
    *) echo "ARM is a or b, not '$arm'"; exit 1 ;;
esac
echo "$(date '+%F %T') stage 167 job on $(hostname): arm $arm, seed $seed"
WARM=stage167/parcel_warm.py THREADS=8 bash $D/runai_warm.sh "${P}_s$seed" $D/bank_causal_nofield_fixedpos 40000 2000 \
    --seed "$seed" --parcels $D/stage167/geo_parcels151.npz --key geometric --keep-step 20000 "${extra[@]}"
echo "arm $arm s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"
echo "$(date '+%F %T') stage 167 job done"

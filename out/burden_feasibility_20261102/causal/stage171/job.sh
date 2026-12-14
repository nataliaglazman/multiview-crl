#!/bin/bash
# Stage 171 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage171/job.sh on the cluster, beside
# parcel_warm.py and geo_parcels151.npz, with stage145/crop_warm.py as its sibling; rules in causal/stage171/NOTES.md,
# written 9 Dec 23:06 and amended 10 Dec 05:51 and 12:34, before any run): the untied arm at one seed, stage 172's
# B80 settings (per-parcel batches, GEO16, 8 units, tail readout) with --untied, 40,000 steps, records every 2,000,
# the step-20,000 model kept, through runai_warm.sh (a finished run is left alone; an unfinished one restarts from
# step 0, as runai_warm.sh does).
#   bash out/burden_feasibility_20261102/stage171/job.sh SEED
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
seed=$1
P=ssl_geo16pb_untied_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_40k_a100
echo "$(date '+%F %T') stage 171 job on $(hostname): untied, seed $seed"
WARM=stage171/parcel_warm.py THREADS=8 bash $D/runai_warm.sh "${P}_s$seed" $D/bank_causal_nofield_fixedpos 40000 2000 \
    --seed "$seed" --parcels $D/stage171/geo_parcels151.npz --key geometric --keep-step 20000 --parcel-batches --untied
echo "untied s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"
echo "$(date '+%F %T') stage 171 job done"

#!/bin/bash
# Stage 166 synthetic training inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage166/job.sh on the
# cluster, beside parcel_warm.py and geo_parcels151.npz, with stage145/crop_warm.py as its sibling; rules in HANDOFF
# section 6, written 8 Dec 19:10, before any run): GEO16 parcel training at one seed, 20,000 steps, records every 2,000,
# through runai_warm.sh (a finished run is left alone, so a restarted pod repeats only an unfinished seed).
#   bash out/burden_feasibility_20261102/stage166/job.sh SEED
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
P=ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_20k_a100
seed=$1
echo "$(date '+%F %T') stage 166 job on $(hostname): seed $seed"
WARM=stage166/parcel_warm.py THREADS=8 bash $D/runai_warm.sh "${P}_s$seed" $D/bank_causal_nofield_fixedpos 20000 2000 \
    --seed "$seed" --parcels $D/stage166/geo_parcels151.npz --key geometric
echo "s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"
echo "$(date '+%F %T') stage 166 job done"

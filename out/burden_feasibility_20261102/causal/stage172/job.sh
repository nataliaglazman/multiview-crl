#!/bin/bash
# Stage 172 inside one Run:ai A100 (copied to out/burden_feasibility_20261102/stage172/job.sh on the cluster, beside
# parcel_warm.py and geo_parcels151.npz, with stage145/crop_warm.py as its sibling; rules in HANDOFF section 6,
# written 10 Dec 05:51, before any run): GEO16 parcel training with per-parcel batches at one seed and one arm, 80,000
# steps, records every 2,000, the step-40,000 model kept, through runai_warm.sh (a finished run is left alone; an
# unfinished one restarts from step 0, as runai_warm.sh does).
#   bash out/burden_feasibility_20261102/stage172/job.sh ARM SEED     (ARM: b80 = stage 167's B, d80 = B + dense readout)
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
arm=$1
seed=$2
case $arm in
    b80) P=ssl_geo16pb_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100; extra=() ;;
    d80) P=ssl_geo16pb_resdense_t104_causal_nofield_fixedpos_codebatch_c8x16_80k_a100; extra=(--readout dense) ;;
    *) echo "ARM is b80 or d80, not '$arm'"; exit 1 ;;
esac
echo "$(date '+%F %T') stage 172 job on $(hostname): arm $arm, seed $seed"
WARM=stage172/parcel_warm.py THREADS=8 bash $D/runai_warm.sh "${P}_s$seed" $D/bank_causal_nofield_fixedpos 80000 2000 \
    --seed "$seed" --parcels $D/stage172/geo_parcels151.npz --key geometric --keep-step 40000 --parcel-batches \
    "${extra[@]}"
echo "arm $arm s$seed: $(tail -1 "$D/logs/${P}_s$seed.log")"
echo "$(date '+%F %T') stage 172 job done"

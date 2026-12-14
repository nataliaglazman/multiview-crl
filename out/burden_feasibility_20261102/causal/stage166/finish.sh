#!/bin/bash
# Stage 166: wait.sh's exports failed on 9 Dec (the runs recorded the cluster's flattened parcel path,
# out/.../stage166/geo_parcels151.npz). Redoes the 15 exports with --parcels pointing at stage 151's parcels.npz (export
# still checks the masks' sha against the run's), then score.py score. The rules step (verdicts) is left to run by hand.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage166
P=ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_20k_a100
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=4
for s in 166 167 168 169 170; do
    run=$D/runs/${P}_s$s
    for args in "" "--untrained" "--shift-tag 2"; do
        tag=$(echo "$args" | tr -d ' -')
        out=$S/exports/geo16_s${s}_${tag:-trained}.npz
        [ -f "$out" ] || nice -n 10 $PY $S/parcel_warm.py export "$run" "$out" $args --parcels $D/causal/stage151/parcels.npz 2>&1 | tail -1
    done
done
n=$(ls $S/exports/*.npz 2> /dev/null | wc -l)
echo "$(date +%H:%M) exports: $n of 15"
[ "$n" = 15 ] || exit 1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date +%H:%M) scoring"
nice -n 10 $PY $S/score.py score $S/score.json $S/exports --jobs 6 || { echo "scoring failed"; exit 1; }
echo "$(date +%H:%M) scored: $S/score.json (rules not yet run)"

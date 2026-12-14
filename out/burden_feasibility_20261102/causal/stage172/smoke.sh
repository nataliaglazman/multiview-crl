#!/bin/bash
# Stage 172 on the PC (rules in HANDOFF section 6, written 10 Dec 05:51), before any submission:
#  1. D80 smoke: --parcel-batches --readout dense (never run together before), GEO16, seed 166, 200 steps, records
#     every 100, --keep-step 100: a step's time and the GPU's peak memory; its four exports (the step-100 model
#     stands in for step 40,000).
#  2. the scorer end to end on one seed: D80's smoke exports, and B80's from stage 167's arm B smoke run (the same
#     trainer settings; exported by stage 172's copy). No verdict can be read; this checks that everything runs.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=out/burden_feasibility_20261102
S=$D/causal/stage172
O=$S/smoke
E=$O/exports
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
BANK=$D/bank_causal_nofield_fixedpos
GEO=$D/causal/stage151/parcels.npz
mkdir -p $O $E
export PYTHONPATH=$D:out/regional_pilot_20261028/shim:. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
echo "$(date '+%F %T') D80 smoke"
rm -rf $O/d80_s166
( while sleep 5; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > $O/gpu_mem.txt &
MON=$!
$PY $S/parcel_warm.py $BANK $O/d80_s166 cold 200 100 --seed 166 --parcels $GEO --key geometric --parcel-batches \
    --readout dense --keep-step 100 --device cuda > $O/d80_s166.log 2>&1
rc=$?
kill $MON
echo "D80 smoke exit $rc, peak GPU memory $(sort -n $O/gpu_mem.txt | tail -1) MiB, $(grep -o '[0-9.]*s/step' $O/d80_s166.log | tail -1)" \
    | tee $O/smoke_summary.txt
[ $rc -eq 0 ] || exit 1
for pair in "d80:$O/d80_s166" "b80:$D/causal/stage167/smoke/b_s166"; do
    IFS=: read -r arm run <<< "$pair"
    for kind in trained at40000 untrained shifttag2; do
        case $kind in
            trained) args=() ;;
            at40000) args=(--checkpoint model_100.pt) ;;
            untrained) args=(--untrained) ;;
            shifttag2) args=(--shift-tag 2) ;;
        esac
        out=$E/${arm}_s166_$kind.npz
        [ -f "$out" ] || $PY $S/parcel_warm.py export $run "$out" "${args[@]}" --parcels $GEO --device cuda 2>&1 | tail -1 \
            | tee -a $O/smoke_summary.txt
    done
done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$(date '+%F %T') scoring the smoke"
nice -n 10 $PY $S/score.py score $O/score_smoke.json $E --seeds 166 --jobs 6 --runs $O/none || { echo "scoring failed"; exit 1; }
$PY $S/score.py rules $O/score_smoke.json --summary $O/rules_smoke.txt || { echo "the rules step failed"; exit 1; }
echo "$(date '+%F %T') SMOKE DONE"

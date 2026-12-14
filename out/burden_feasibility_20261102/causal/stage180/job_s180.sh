#!/bin/bash
# Stage 180 inside one Run:ai A100 job (rules in causal/stage180/NOTES.md, written 11 Dec about 08:10, before any
# result). Part A: stage 157's train_ae.py, unchanged, at 1 mm with 64 units, seeds 42, 1, 2 (restart-safe). Part B:
# wide1mm.py score. Only score.json, the training records and the logs are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage180/job_s180.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage180
export PYTHONPATH=$D/stage180:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 180 on $(hostname)"
python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), 'GiB')"
echo "$(date '+%F %T') part A: the 1 mm autoencoders at 64 units"
for seed in 42 1 2; do
    tag=ae192_u64_s$seed
    out=$O/$tag
    if [[ -s $out/training.json ]]; then
        echo "$tag already trained"
    else
        echo "$(date '+%F %T') $tag"
        python "$D/stage180/train_ae.py" "$A/bank_n4_192" "$out" --edge 192 --units 64 --seed "$seed" \
            --device cuda > "$O/logs/train_$tag.log" 2>&1 \
            || { echo "$tag failed: $(tail -3 "$O/logs/train_$tag.log")"; exit 1; }
    fi
    cp "$out/training.json" "$O/training_$tag.json"
    grep -E '^(t1|flair) ' "$O/logs/train_$tag.log" | cut -c1-160 || true
done
echo "$(date '+%F %T') part B: the readouts"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
python "$D/stage180/wide1mm.py" score "$O/score.json" --exports1 "$A/stage157/exports" --ae1 "$A/stage157" \
    --ae1-wide "$O" --exports20 "$A/stage131/exports" --exports150 "$A/stage150" --ae20 "$A/stage157" \
    --ae-wide "$A/stage175" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --v3 "$D/stage180/v3_reference.json" > "$O/logs/score.log" 2>&1 \
    || { echo "part B failed: $(tail -3 "$O/logs/score.log")"; exit 1; }
grep -E "subjects|^SCORE" "$O/logs/score.log" | cut -c1-300 || true
for f in "$O/score.json" "$O"/training_ae192_u*_s*.json "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 180 DONE"

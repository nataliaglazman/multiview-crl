#!/bin/bash
# Stage 175 inside one Run:ai A100 job (rules in causal/stage175/NOTES.md, written 10 Dec about 17:05, before any
# result). Part A: stage 157's train_ae.py, unchanged, at 2 mm with 64 and 512 units, seeds 42, 1, 2 (restart-safe).
# Part B: width.py score. Only score.json, the training records and the logs are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage175/job_s175.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage175
export PYTHONPATH=$D/stage175:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 175 on $(hostname)"
python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), 'GiB')"
echo "$(date '+%F %T') part A: the 2 mm autoencoders at 64 and 512 units"
for units in 64 512; do
    for seed in 42 1 2; do
        tag=ae96_u${units}_s$seed
        out=$O/$tag
        if [[ -s $out/training.json ]]; then
            echo "$tag already trained"
        else
            echo "$(date '+%F %T') $tag"
            python "$D/stage175/train_ae.py" "$A/bank_n4_96" "$out" --edge 96 --units "$units" --seed "$seed" \
                --device cuda > "$O/logs/train_$tag.log" 2>&1 \
                || { echo "$tag failed: $(tail -3 "$O/logs/train_$tag.log")"; exit 1; }
        fi
        cp "$out/training.json" "$O/training_$tag.json"
        grep -E '^(t1|flair) ' "$O/logs/train_$tag.log" | cut -c1-160 || true
    done
done
echo "$(date '+%F %T') part B: the readouts"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
python "$D/stage175/width.py" score "$O/score.json" --exports20 "$A/stage131/exports" --exports150 "$A/stage150" \
    --ae20 "$A/stage157" --ae-wide "$O" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/score.log" 2>&1
grep -E "^whole|^own|^SCORE" "$O/logs/score.log" | cut -c1-300 || true
for f in "$O/score.json" "$O"/training_ae96_u*_s*.json "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 175 DONE"

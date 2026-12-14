#!/bin/bash
# Stage 157 step 2 inside one Run:ai A100 job (rules in HANDOFF section 6, written 8 Dec about 09:35, before any
# result; 20 units by the user's choice of 8 Dec): 20-unit autoencoders, stage157/train_ae.py (stage 144's with a
# 20-unit code and float16 storage), at 1 mm on adni/bank_n4_192 and at 2 mm on adni/bank_n4_96, seeds 42, 1 and 2,
# one after another (2 mm first: minutes each). Safe to restart (Run:ai reruns a preempted pod from the top): a run
# whose training.json exists is kept, any other trains again from its start. The exports stay on the cluster; only
# the six training.json files (epochs and validation curves) and the logs are meant to leave it.
#   bash out/burden_feasibility_20261102/stage157/job_s157b.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage157
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 157 step 2 on $(hostname)"
python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), 'GiB')"
for edge in 96 192; do
    for seed in 42 1 2; do
        tag=ae${edge}_u20_s$seed
        out=$O/$tag
        if [[ -s $out/training.json ]]; then
            echo "$tag already trained"
        else
            echo "$(date '+%F %T') $tag"
            python "$D/stage157/train_ae.py" "$A/bank_n4_$edge" "$out" --edge "$edge" --units 20 --seed "$seed" \
                --device cuda > "$O/logs/train_$tag.log" 2>&1 \
                || { echo "$tag failed: $(tail -3 "$O/logs/train_$tag.log")"; exit 1; }
        fi
        cp "$out/training.json" "$O/training_$tag.json"
        grep -E '^(t1|flair) ' "$O/logs/train_$tag.log" | cut -c1-160 || true
    done
done
for f in "$O"/training_ae*_u20_s*.json "$O"/logs/train_ae*_u20_s*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 157 step 2 DONE"

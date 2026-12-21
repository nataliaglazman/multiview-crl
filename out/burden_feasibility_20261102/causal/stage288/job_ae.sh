#!/bin/bash
# Stage 288's autoencoder ladder inside one Run:ai V100 job (rules in causal/stage288/NOTES.md, written 21 Dec before
# any of its runs or code). Stage 175's train_ae.py (stage 157's d78e55d1917a), unchanged, at 2 mm with 256, 128, 32, 16
# and 8 units, seeds 42, 1, 2, in turn (restart-safe: an autoencoder whose training.json exists is done; train_ae.py
# writes it last). 512 and 64 units are stage 175's. Then ae_loss288.py recomputes every split's reconstruction loss
# for all 21 autoencoders from their saved weights. Only the training records, ae_losses.json and the logs are meant to
# leave the cluster. Run inside Run:ai:
#   bash out/burden_feasibility_20261102/stage288/job_ae.sh
# Stage 175's job_s175.sh (part A), adapted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage288
[ "$(sha256sum $D/stage175/train_ae.py | cut -c1-12)" = d78e55d1917a ] \
    || { echo "REFUSED: stage175/train_ae.py is not stage 157's d78e55d1917a"; exit 2; }
LOSS_SHA=$(sha256sum $D/stage288/ae_loss288.py | cut -c1-12)
export PYTHONPATH=$D/stage175:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p "$O/logs" "$O/ae"
echo "$(date '+%F %T') stage 288 autoencoders on $(hostname); ae_loss288.py $LOSS_SHA"
python -c "import torch; p = torch.cuda.get_device_properties(0); print('gpu', p.name, round(p.total_memory / 2**30, 1), 'GiB')"
runs=()
for units in 256 128 32 16 8; do
    for seed in 42 1 2; do
        tag=ae96_u${units}_s$seed
        out=$O/ae/$tag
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
        runs+=("$out")
    done
done
for units in 512 64; do
    for seed in 42 1 2; do
        test -s "$A/stage175/ae96_u${units}_s$seed/training.json" || { echo "missing stage 175's ae96_u${units}_s$seed"; exit 1; }
        runs+=("$A/stage175/ae96_u${units}_s$seed")
    done
done
echo "$(date '+%F %T') reconstruction losses of ${#runs[@]} autoencoders"
python "$D/stage288/ae_loss288.py" "$A/bank_n4_96" "$O/ae_losses.json" "${runs[@]}" --device cuda \
    > "$O/logs/ae_losses.log" 2>&1 || { echo "ae_loss288.py failed: $(tail -3 "$O/logs/ae_losses.log")"; exit 1; }
grep -q '^AE LOSSES' "$O/logs/ae_losses.log" || { echo "ae_loss288.py did not finish"; exit 1; }
for f in "$O/ae_losses.json" "$O"/training_ae96_u*_s*.json "$O"/logs/train_ae96_*.log "$O/logs/ae_losses.log"; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo DONE > "$O/DONE_ae"
echo "$(date '+%F %T') stage 288 autoencoders DONE"

#!/bin/bash
# Stage 176 inside one Run:ai GPU job per seed (rules in causal/stage176/NOTES.md, written 10 Dec about 18:15, before
# any result; route amended about 18:30, before any result): the seed's two decoders, from stage 131's contrastive
# code and stage 157's 20-unit autoencoder (one per view, so both arms of a seed train on the same GPU), then, in
# whichever job finishes last with all six decoders trained, decode.py maps. Any GPU type: the job needs about 5 GB.
# Safe to restart (Run:ai reruns a preempted pod from the top): a decoder whose training.json exists is kept. Only
# score.json, training_*.json, maps.npz and the logs are meant to leave the cluster; each is checked here for anything
# shaped like a subject ID.
#   bash out/burden_feasibility_20261102/stage176/job.sh SEED     (42, 1 or 2; or: job.sh maps, the maps step alone)
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage176
B=$A/bank_n4_96
SEEDS="42 1 2"
WHAT=$1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH=$D/stage176:$D/stage157:$D/stage115:$D/stage112b:$D/stage105:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs" "$O/decoders"
echo "$(date '+%F %T') stage 176 $WHAT on $(hostname)"
python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30, 1), 'GiB')"
codes() { # ARM SEED
    case $1 in
        C) echo "$A/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s$2.npz" ;;
        A) echo "$A/stage157/ae96_u20_s$2/trained.npz" ;;
    esac
}
trained() { [[ -s $O/decoders/$1/training.json ]]; }
if [ "$WHAT" != maps ]; then
    case " $SEEDS " in *" $WHAT "*) ;; *) echo "SEED must be one of $SEEDS or maps"; exit 1 ;; esac
    for arm in C A; do
        tag=${arm}_s$WHAT
        if trained "$tag"; then
            echo "$tag already trained"
        else
            echo "$(date '+%F %T') $tag"
            python "$D/stage176/decode.py" train "$B" "$(codes "$arm" "$WHAT")" "$O/decoders/$tag" --seed "$WHAT" \
                --device cuda > "$O/logs/train_$tag.log" 2>&1 \
                || { echo "$tag failed: $(tail -3 "$O/logs/train_$tag.log")"; exit 1; }
        fi
        cp "$O/decoders/$tag/training.json" "$O/training_$tag.json"
        grep -E '^(t1|flair) ' "$O/logs/train_$tag.log" | cut -c1-160 || true
    done
fi
for arm in C A; do  # the maps need all six decoders: the last job to finish runs them
    for seed in $SEEDS; do
        trained "${arm}_s$seed" || { echo "${arm}_s$seed is not trained yet; its job runs the maps"; exit 0; }
    done
done
exec 9> "$O/maps.lock"
flock -n 9 || { echo "another job is running the maps"; exit 0; }
[ -s "$O/maps_check.txt" ] && { echo "the maps are already done"; exit 0; }
maps_args=()
for arm in C A; do
    for seed in $SEEDS; do maps_args+=(--rep "${arm}_s$seed" "$(codes "$arm" "$seed")" "$O/decoders/${arm}_s$seed"); done
done
for seed in $SEEDS; do
    maps_args+=(--own "A_s$seed" "$(codes A "$seed")" "$A/stage157/ae96_u20_s$seed/models.pt")
done
echo "$(date '+%F %T') maps"
python "$D/stage176/decode.py" maps "$O/score.json" "$O/maps.npz" --bank "$B" "${maps_args[@]}" \
    --scans "$A/stage105/anchors.csv" --manifest "$B/manifest.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" \
    --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" --device cuda \
    > "$O/logs/maps.log" 2>&1 || { echo "maps failed: $(tail -3 "$O/logs/maps.log")"; exit 1; }
grep -E '^(G_|V_|D_)' "$O/logs/maps.log" || true
for f in "$O/score.json" "$O"/training_*.json "$O"/logs/*.log; do
    if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then echo "$f holds a subject ID"; exit 1; fi
done
python - "$O/maps.npz" "$O/maps_check.txt" << 'EOF'
import re, sys
import numpy as np
m = np.load(sys.argv[1])
bad = [k for k in m.files if re.search(r"\d{3}_S_\d", k) or m[k].dtype != np.float16 or m[k].shape != (96, 96, 96)]
if bad:
    sys.exit("maps.npz holds something other than 96^3 float16 maps: " + str(bad))
open(sys.argv[2], "w").write(f"ok: {len(m.files)} maps, 96^3 float16, keys {' '.join(m.files)}\n")
EOF
echo "$(date '+%F %T') stage 176 DONE"

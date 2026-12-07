#!/bin/bash
# Stage 133 part B inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 5 Dec about 10:49, before any
# result): B1, the cross-view R2 of stage 120's autoencoder (trained and untrained), stage 112b's three codes, their
# twins and the method's charts, and the image's PCA components; B2, stage 112b's benchmark (unchanged; the committed
# adni_confounding.py and adni_anchors.py beside this script) with leave-one-anchor-out sets and the 20-unit code with
# its anchors' linear directions projected out. Only s133_adni.json and score.json (aggregates) leave the cluster.
#   bash out/burden_feasibility_20261102/stage133/job_s133.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage133
F=$A/stage112/floors
export PYTHONPATH=$D/stage133:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 133 on $(hostname)"
python -c "import why_transfer, adni_anchors as A, adni_confounding as C
assert A.__file__.endswith('/stage133/adni_anchors.py') and C.__file__.endswith('/stage133/adni_confounding.py')
print('the pinned copies from stage133')"
codes=()
floors=()
charts=()
for pick in c2:16:2 c:20:42 c3:32:1; do  # stage 112b's three picks
    IFS=: read -r folder units seed <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")
    charts+=("$A/stage90/$folder/charts")
done
echo "$(date '+%F %T') B1 cross-view"
OMP_NUM_THREADS=8 python "$D/stage133/why_transfer.py" adni "$O/s133_adni.json" \
    --codes "${codes[@]}" "autoencoder=$A/stage120/trained.npz" \
    --floors "${floors[@]}" "autoencoder=$A/stage120/untrained.npz" \
    --charts "${charts[@]}" --bank "$A/bank_n4_64" > "$O/logs/adni.log" 2>&1
echo "$(date '+%F %T') B2 positive control"
python "$D/stage133/why_transfer.py" control "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --tables "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" --bank "$A/bank_n4_64" \
    --jobs 30 > "$O/logs/control.log" 2>&1
for f in s133_adni.json score.json; do
    if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/$f"; then echo "$f holds a subject ID"; exit 1; fi
done
echo "$(date '+%F %T') stage 133 DONE"

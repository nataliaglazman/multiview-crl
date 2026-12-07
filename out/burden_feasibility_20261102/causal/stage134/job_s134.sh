#!/bin/bash
# Stage 134 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 5 Dec about 15:13, before any result):
# stage 105's anatomy readout (adni_anchors.py score, the committed copy beside this script, unchanged) on stage 120's
# 64^3 autoencoder and the 16^3 one, each with its untrained network, beside stage 112b's three picks with their
# twins, the method's charts of those picks (linked into one folder) and the image's PCA components. Only score.json
# (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage134/job_s134.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage134
F=$A/stage112/floors  # stage 112's twins, as stages 112b-133 used them
export PYTHONPATH=$D/stage134:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs" "$O/charts"
echo "$(date '+%F %T') stage 134 on $(hostname)"
python -c "import adni_anchors as A
assert A.__file__.endswith('/stage134/adni_anchors.py'), A.__file__
print('the pinned adni_anchors.py from stage134')"
codes=()
floors=()
for pick in c2:16:2:11 c:20:42:14 c3:32:1:24; do  # stage 112b's three picks and their method charts
    IFS=: read -r folder units seed width <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")
    chart=$A/stage90/$folder/charts/${name}_u$width.npz
    test -f "$chart" || { echo "missing $chart"; exit 1; }
    ln -sf "$(realpath "$chart")" "$O/charts/"
done
codes+=("ae64=$A/stage120/trained.npz" "ae16=$A/stage115b_autoencoder/trained.npz")
floors+=("ae64=$A/stage120/untrained.npz" "ae16=$A/stage115b_autoencoder/untrained.npz")
python "$D/stage134/adni_anchors.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" --floors "${floors[@]}" --charts "$O/charts" \
    --bank "$A/bank_n4_64" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{4}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 134 DONE"

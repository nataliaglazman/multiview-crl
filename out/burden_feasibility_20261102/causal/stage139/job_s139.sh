#!/bin/bash
# Stage 139 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 7 Dec about 00:52, before any result):
# the own parts of every UCSFFSX7 measure (stage 138's copy, which stays in adni/stage138/) and stage 112's own parts of
# the five anchors (stage 112b's covariate tables), read from stage 138's representations: own_parts.py beside this
# script, with the pinned adni_anchors.py, shared_measures.py and adni_confounding.py. Also the replicas of stage 134's
# seven anchors and stage 112b's own shares. Only score.json (aggregates) is meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage139/job_s139.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage139
F=$A/stage112/floors  # stage 112's twins, as stages 112b-138 used them
export PYTHONPATH=$D/stage139:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs" "$O/charts"
echo "$(date '+%F %T') stage 139 on $(hostname)"
python -c "import adni_anchors as A, shared_measures as S, adni_confounding as C, own_parts as O
for m in (A, S, C, O):
    assert m.__file__.endswith('/stage139/' + m.__name__ + '.py'), m.__file__
print('the pinned adni_anchors.py, shared_measures.py and adni_confounding.py, and own_parts.py, from stage139')"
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
python "$D/stage139/own_parts.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --tables "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" --codes "${codes[@]}" \
    --floors "${floors[@]}" --charts "$O/charts" --bank "$A/bank_n4_64" --stage134 "$A/stage134/score.json" \
    --stage122 "$A/stage122/score.json" > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 139 DONE"

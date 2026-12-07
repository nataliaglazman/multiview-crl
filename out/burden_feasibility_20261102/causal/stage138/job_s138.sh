#!/bin/bash
# Stage 138 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 6 Dec about 20:20, before any result):
# every UCSFFSX7 measure read from stage 134's representations (shared_measures.py score, beside this script, with the
# pinned adni_anchors.py from stage 134), and the replica of stage 134's seven anchors. UCSFFSX7 sits in
# adni/stage138/ and stays on the cluster; only score.json (aggregates) is meant to leave it.
#   bash out/burden_feasibility_20261102/stage138/job_s138.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage138
F=$A/stage112/floors  # stage 112's twins, as stages 112b-134 used them
export PYTHONPATH=$D/stage138:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 THREADS=16
mkdir -p "$O/logs" "$O/charts"
echo "$(date '+%F %T') stage 138 on $(hostname)"
python -c "import adni_anchors as A, shared_measures as S
assert A.__file__.endswith('/stage138/adni_anchors.py'), A.__file__
assert S.__file__.endswith('/stage138/shared_measures.py'), S.__file__
print('the pinned adni_anchors.py and shared_measures.py from stage138')"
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
python "$D/stage138/shared_measures.py" score "$O/score.json" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$O/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" --codes "${codes[@]}" \
    --floors "${floors[@]}" --charts "$O/charts" --bank "$A/bank_n4_64" --stage134 "$A/stage134/score.json" \
    > "$O/logs/score.log" 2>&1
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O/score.json"; then echo "score.json holds a subject ID"; exit 1; fi
echo "$(date '+%F %T') stage 138 DONE"

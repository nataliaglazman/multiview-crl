#!/bin/bash
# Stage 115 inside one Run:ai job (rules in HANDOFF section 6, written 3 Dec about 11:05, amended about 11:15): causal
# discovery with causal-learn's PC on each ruled pick's method chart (11 and 14 units) and its untrained twin's top
# shared directions at the same width, with the UPenn plasma markers, MMSE and the covariates, plain and with
# background knowledge (amended about 11:20 and 11:30). No training and no GPU. causal-learn and the packages it
# imports that the container lacks are installed offline from stage115/wheels into adni/stage115/vendor. Only
# graphs.json and s115.txt (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage115/job_s115.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage115
F=$A/stage112/floors  # stage 112's twins
PY=python3.12
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 115 on $(hostname)"
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" "$O/upenn_plasma.csv" \
    "$O/mmse.csv"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
rm -rf "$O/vendor"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$O/vendor:$D/stage115:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import numpy, matplotlib, causallearn; from causallearn.search.ConstraintBased.PC import pc
print('numpy', numpy.__version__, '| matplotlib', matplotlib.__version__, '| causal-learn imports')"
codes=()
floors=()
charts=()
for pick in c2:16:2:11 c:20:42:14; do  # folder, units, seed, the method chart's width (stage 90's reading + 1)
    IFS=: read -r folder units seed width <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    chart=$A/stage90/$folder/charts/${name}_u$width.npz
    for f in "$A/stage90/$folder/exports/$name.npz" "$F/$name.npz" "$chart"; do
        test -f "$f" || { echo "missing $f"; exit 1; }
    done
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")  # the twin enters as its top shared directions at the chart's width
    charts+=("$name=$chart")
done
echo "$(date '+%F %T') scoring"
$PY "$D/stage115/biomarker_graph.py" score "$O/graphs.json" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" \
    --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$O/upenn_plasma.csv" \
    --mmse "$O/mmse.csv" --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" --jobs 16 > "$O/logs/score.log" 2>&1
$PY "$D/stage115/biomarker_graph.py" read "$O/graphs.json" --summary "$O/s115.txt" > /dev/null
grep -E "^B1|subjects:" "$O/s115.txt"
echo "$(date '+%F %T') stage 115 DONE"

#!/bin/bash
# Stage 117b inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 3 Dec about 23:30): stage 117's data;
# PC (linear block test, age as a spline and as one column) and FCI (linear with age as a spline; kernel with age as
# one column), background knowledge on, with every edge saved. stage117/ holds full_graph.py beside stage 117's
# age_check.py and commit f0dd7bb's biomarker_graph.py and block_graph.py; causal-learn is installed offline from
# stage115/wheels. Only graphs_117b.json and s117b.txt (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage117/job_s117b.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage117
F=$A/stage112/floors
PY=python3.12
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 117b on $(hostname)"
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$A/stage115/upenn_plasma.csv" "$A/stage115/mmse.csv" "$A/stage115/blocks.json"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
rm -rf "$O/vendor"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$O/vendor:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import full_graph as FG; S = FG.S; from causallearn.search.ConstraintBased.FCI import fci
assert all(m.__file__.endswith('/stage117/' + n) for m, n in ((FG, 'full_graph.py'), (S, 'age_check.py'),
           (S.G, 'biomarker_graph.py'), (S.B, 'block_graph.py'))), 'stage 117b must import stage 117 copies'
print('causal-learn imports FCI; modules from stage117')"
codes=()
floors=()
charts=()
for pick in c2:16:2:11 c:20:42:14; do
    IFS=: read -r folder units seed width <<< "$pick"
    name=adni_codebatch_predict1_c${units}_20k_s$seed
    for f in "$A/stage90/$folder/exports/$name.npz" "$F/$name.npz" "$A/stage90/$folder/charts/${name}_u$width.npz"; do
        test -f "$f" || { echo "missing $f"; exit 1; }
    done
    codes+=("$name=$A/stage90/$folder/exports/$name.npz")
    floors+=("$name=$F/$name.npz")
    charts+=("$name=$A/stage90/$folder/charts/${name}_u$width.npz")
done
echo "$(date '+%F %T') scoring"
$PY "$D/stage117/full_graph.py" score "$O/graphs_117b.json" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" --jobs 30 > "$O/logs/full_graph.log" 2>&1
$PY "$D/stage117/full_graph.py" read "$O/graphs_117b.json" --summary "$O/s117b.txt" \
    --reference "$A/stage115/blocks.json" > /dev/null
grep -E "replica|cpu seconds" "$O/s117b.txt"
echo "$(date '+%F %T') stage 117b DONE"

#!/bin/bash
# Stage 117 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 3 Dec about 22:50): stage 115b's data;
# causal-learn's PC with the linear block test and background knowledge, with age as a restricted cubic spline block
# and as one column (the replica of 115b), and the image's marginal and age- and sex-conditional tests against each
# marker (kernel and linear). stage117/ holds age_check.py and commit f0dd7bb's biomarker_graph.py and block_graph.py
# (stage 115's modules); causal-learn is installed offline from stage115/wheels. Only age_check.json and s117.txt
# (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage117/job_s117.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage117
F=$A/stage112/floors
PY=python3.12
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 117 on $(hostname)"
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$A/stage115/upenn_plasma.csv" "$A/stage115/mmse.csv" "$A/stage115/blocks.json"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
rm -rf "$O/vendor"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$O/vendor:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import age_check as S; from causallearn.utils.KCI.KCI import KCI_CInd
assert all(m.__file__.endswith('/stage117/' + n) for m, n in ((S, 'age_check.py'), (S.G, 'biomarker_graph.py'),
           (S.B, 'block_graph.py'))), 'stage 117 must import its own copies'
print('causal-learn imports; modules from stage117')"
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
$PY "$D/stage117/age_check.py" score "$O/age_check.json" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" --jobs 30 > "$O/logs/age_check.log" 2>&1
$PY "$D/stage117/age_check.py" read "$O/age_check.json" --summary "$O/s117.txt" \
    --reference "$A/stage115/blocks.json" > /dev/null
grep -E "replica|^A1|^B1" "$O/s117.txt"
echo "$(date '+%F %T') stage 117 DONE"

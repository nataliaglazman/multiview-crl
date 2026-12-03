#!/bin/bash
# Stage 115b inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 3 Dec about 12:20): stage 115's data
# with the image as one block node; causal-learn's PC with a block test (kernel: KCI with median widths; linear:
# partial canonical correlations), plain and with background knowledge; 50 subsamples of 80% without replacement.
# causal-learn is installed offline from stage115/wheels, as in job_s115.sh. Only blocks.json and s115b.txt
# (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage115/job_s115b.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage115
F=$A/stage112/floors
PY=python3.12
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 115b on $(hostname)"
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$O/upenn_plasma.csv" "$O/mmse.csv"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
rm -rf "$O/vendor_b"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor_b" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$O/vendor_b:$D/stage115:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "from causallearn.utils.KCI.KCI import KCI_CInd; from causallearn.search.ConstraintBased.PC import pc; print('causal-learn imports')"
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
$PY "$D/stage115/block_graph.py" score "$O/blocks.json" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$O/upenn_plasma.csv" --mmse "$O/mmse.csv" --codes "${codes[@]}" \
    --floors "${floors[@]}" --charts "${charts[@]}" --jobs 30 > "$O/logs/blocks.log" 2>&1
$PY "$D/stage115/block_graph.py" read "$O/blocks.json" --summary "$O/s115b.txt" > /dev/null
grep -E "^B2" "$O/s115b.txt"
echo "$(date '+%F %T') stage 115b DONE"

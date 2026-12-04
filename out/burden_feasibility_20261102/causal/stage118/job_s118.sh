#!/bin/bash
# Stage 118 inside one CPU-only Run:ai job per group (rules in HANDOFF section 6, written 4 Dec about 00:30):
# GROUP=refs (16 units seed 2 and 20 units seed 42, with stage 112's twins), c64 or c256 (seeds 42, 1 and 2, with
# stage 118's twins). Each code and its twin as their top 14 shared directions (views reduced to 32 components first);
# stage 117's marker tests and stage 117b's PC and FCI, every edge saved. stage118/ holds wide_graph.py; stage117/
# the modules it imports (age_check.py, full_graph.py and commit f0dd7bb's biomarker_graph.py and block_graph.py).
# causal-learn is installed offline from stage115/wheels. Only graphs.json and s118.txt (aggregates) are meant to
# leave the cluster.
#   GROUP=c64 bash out/burden_feasibility_20261102/stage118/job_s118.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
GROUP=${GROUP:?set GROUP to refs, c64 or c256}
O=$A/stage118/$GROUP
PY=python3.12
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 118 $GROUP on $(hostname)"
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$A/stage115/upenn_plasma.csv" "$A/stage115/mmse.csv"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
codes=()
floors=()
add() { # LABEL EXPORT TWIN
    test -f "$2" || { echo "missing $2"; exit 1; }
    test -f "$3" || { echo "missing $3"; exit 1; }
    codes+=("$1=$2")
    floors+=("$1=$3")
}
case "$GROUP" in
    refs)
        add c16s2 "$A/stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz" \
            "$A/stage112/floors/adni_codebatch_predict1_c16_20k_s2.npz"
        add c20s42 "$A/stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz" \
            "$A/stage112/floors/adni_codebatch_predict1_c20_20k_s42.npz"
        ;;
    c64 | c256)
        w=${GROUP#c}
        folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
        for s in 42 1 2; do
            name=adni_codebatch_predict1_c${w}_20k_s$s
            add "c${w}s$s" "$A/$folder/exports/$name.npz" "$A/stage118/floors/$name.npz"
        done
        ;;
    *) echo "GROUP must be refs, c64 or c256"; exit 1 ;;
esac
rm -rf "$O/vendor"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$O/vendor:$D/stage118:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import wide_graph as W; S = W.S; from causallearn.search.ConstraintBased.FCI import fci
assert W.__file__.endswith('/stage118/wide_graph.py'), W.__file__
assert all(m.__file__.endswith('/stage117/' + n) for m, n in ((W.FG, 'full_graph.py'), (S, 'age_check.py'),
           (S.G, 'biomarker_graph.py'), (S.B, 'block_graph.py'))), 'stage 118 must import stage 117 copies'
print('causal-learn imports FCI; modules from stage118 and stage117')"
echo "$(date '+%F %T') scoring ${#codes[@]} codes"
$PY "$D/stage118/wide_graph.py" score "$O/graphs.json" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --codes "${codes[@]}" --floors "${floors[@]}" --jobs 30 > "$O/logs/score.log" 2>&1
$PY "$D/stage118/wide_graph.py" read "$O/graphs.json" --summary "$O/s118.txt" > /dev/null
grep -E "keeps" "$O/s118.txt" | head -12
echo "$(date '+%F %T') stage 118 $GROUP DONE"

#!/bin/bash
# Stage 119 inside one CPU-only Run:ai job per group (rules in HANDOFF section 6, written 4 Dec about 09:15): stage
# 117b's graphs (GROUP=charts: the two picks' method charts against their twins) or stage 118's (GROUP=refs, c64 or
# c256: the top 14 shared directions), full-sample graphs only, each with and without MMSE as a sink. stage119/ holds
# sink_graph.py; stage118/ wide_graph.py and compare.py; stage117/ the modules they import (age_check.py,
# full_graph.py and commit f0dd7bb's biomarker_graph.py and block_graph.py). causal-learn is installed offline from
# stage115/wheels. Only s119.json, s119.txt and consensus.json (aggregates) are meant to leave the cluster.
#   GROUP=charts bash out/burden_feasibility_20261102/stage119/job_s119.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
GROUP=${GROUP:?set GROUP to charts, refs, c64 or c256}
O=$A/stage119/$GROUP
PY=python3.12
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 119 $GROUP on $(hostname)"
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$A/stage115/upenn_plasma.csv" "$A/stage115/mmse.csv"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
codes=()
floors=()
charts=()
add() { # LABEL EXPORT TWIN
    test -f "$2" || { echo "missing $2"; exit 1; }
    test -f "$3" || { echo "missing $3"; exit 1; }
    codes+=("$1=$2")
    floors+=("$1=$3")
}
case "$GROUP" in
    charts)
        for pick in c2:16:2:11 c:20:42:14; do
            IFS=: read -r folder units seed width <<< "$pick"
            name=adni_codebatch_predict1_c${units}_20k_s$seed
            add "$name" "$A/stage90/$folder/exports/$name.npz" "$A/stage112/floors/$name.npz"
            chart=$A/stage90/$folder/charts/${name}_u$width.npz
            test -f "$chart" || { echo "missing $chart"; exit 1; }
            charts+=("$name=$chart")
        done
        reference=(--reference "$A/stage117/graphs_117b.json" --blocks "$A/stage115/blocks.json")
        ;;
    refs)
        add c16s2 "$A/stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz" \
            "$A/stage112/floors/adni_codebatch_predict1_c16_20k_s2.npz"
        add c20s42 "$A/stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz" \
            "$A/stage112/floors/adni_codebatch_predict1_c20_20k_s42.npz"
        reference=(--reference "$A/stage118/refs/graphs.json")
        ;;
    c64 | c256)
        w=${GROUP#c}
        folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
        for s in 42 1 2; do
            name=adni_codebatch_predict1_c${w}_20k_s$s
            add "c${w}s$s" "$A/$folder/exports/$name.npz" "$A/stage118/floors/$name.npz"
        done
        reference=(--reference "$A/stage118/$GROUP/graphs.json")
        ;;
    *) echo "GROUP must be charts, refs, c64 or c256"; exit 1 ;;
esac
rm -rf "$O/vendor"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$O/vendor" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$O/vendor:$D/stage119:$D/stage118:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import sink_graph as SG; S = SG.S; from causallearn.search.ConstraintBased.FCI import fci
assert SG.__file__.endswith('/stage119/sink_graph.py'), SG.__file__
assert all(m.__file__.endswith(n) for m, n in ((SG.WG, '/stage118/wide_graph.py'), (SG.C, '/stage118/compare.py'),
           (SG.FG, '/stage117/full_graph.py'), (S, '/stage117/age_check.py'), (S.G, '/stage117/biomarker_graph.py'),
           (S.B, '/stage117/block_graph.py'))), 'stage 119 must import the stage 117 and 118 copies'
print('causal-learn imports FCI; modules from stage119, stage118 and stage117')"
echo "$(date '+%F %T') scoring ${#codes[@]} codes"
$PY "$D/stage119/sink_graph.py" score "$O/s119.json" --group "$GROUP" --scans "$A/stage105/anchors.csv" \
    --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
    --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
    --codes "${codes[@]}" --floors "${floors[@]}" ${charts[@]:+--charts "${charts[@]}"} --jobs 30 \
    > "$O/logs/score.log" 2>&1
$PY "$D/stage119/sink_graph.py" read "$O/s119.json" --summary "$O/s119.txt" --consensus "$O/consensus.json" \
    "${reference[@]}" > /dev/null
grep -E "replica|out of a sink" "$O/s119.txt"
echo "$(date '+%F %T') stage 119 $GROUP DONE"

#!/bin/bash
# Stage 124 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 4 Dec about 12:05, before this code
# ran): part A, stage 120's 64^3 autoencoder (trained and untrained) through stages 117-121's analyses; part S, what
# separates p-tau217 from the image, for the autoencoder and every contrastive group (charts: stage 117b's state;
# refs, c64, c256: stage 118's). stage124/ holds ae_graph.py; stage121/ spline_graph.py; stage119/ sink_graph.py;
# stage118/ wide_graph.py and compare.py; stage117/ the modules they import. Only the s124*.json and s124*.txt reports
# (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage124/job_s124.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage124
PY=python3.12
PARENT=$A/stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz
echo "$(date '+%F %T') stage 124 on $(hostname)"
TABLES=(--scans "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv"
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv"
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv")
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$A/stage115/upenn_plasma.csv" "$A/stage115/mmse.csv" "$A/stage120/trained.npz" "$A/stage120/untrained.npz" \
    "$A/stage120/graphs.csv" "$PARENT" "$A/stage121/charts/s121.json"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
V=$O/vendor
rm -rf "$V"
mkdir -p "$O/logs"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$V" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$V:$D/stage124:$D/stage121:$D/stage119:$D/stage118:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import ae_graph as AG; S = AG.S
assert AG.__file__.endswith('/stage124/ae_graph.py'), AG.__file__
assert all(m.__file__.endswith(n) for m, n in ((AG.SP, '/stage121/spline_graph.py'), (AG.SG, '/stage119/sink_graph.py'),
           (AG.SP.C, '/stage118/compare.py'), (AG.SG.WG, '/stage118/wide_graph.py'), (AG.FG, '/stage117/full_graph.py'),
           (S, '/stage117/age_check.py'), (S.G, '/stage117/biomarker_graph.py'), (S.B, '/stage117/block_graph.py'),
           (AG.A, '/stage112b/adni_anchors.py'))), 'stage 124 must import the copies'
print('modules from stage124, stage121, stage119, stage118, stage117 and stage112b')"
echo "$(date '+%F %T') part A: the autoencoder"
$PY "$D/stage124/ae_graph.py" ae "$O" "${TABLES[@]}" --parent "$PARENT" --trained "$A/stage120/trained.npz" \
    --untrained "$A/stage120/untrained.npz" --reference-counts "$A/stage121/charts/s121.json" --jobs 30 \
    > "$O/logs/ae.log" 2>&1
for GROUP in charts refs c64 c256; do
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
            ;;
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
    esac
    echo "$(date '+%F %T') part S: $GROUP (${#codes[@]} codes)"
    $PY "$D/stage124/ae_graph.py" separate "$O/s124_sep_$GROUP.json" --group "$GROUP" "${TABLES[@]}" \
        --codes "${codes[@]}" --floors "${floors[@]}" ${charts[@]:+--charts "${charts[@]}"} --jobs 30 \
        > "$O/logs/sep_$GROUP.log" 2>&1
done
$PY "$D/stage124/ae_graph.py" read "$O" --summary "$O/s124.txt" --stage120 "$A/stage120/graphs.csv" > /dev/null
grep -E "replica" "$O/s124.txt"
echo "$(date '+%F %T') stage 124 DONE"

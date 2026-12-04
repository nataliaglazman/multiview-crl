#!/bin/bash
# Stage 121 part B inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 4 Dec about 10:45): for each
# group in turn (charts: stage 117b's state; refs, c64, c256: stage 118's), PC and FCI with stage 117's linear test
# (age as a spline) and with every conditioning node entered flexibly (allspline), full sample and 50 subsamples.
# stage121/ holds spline_graph.py; stage119/ sink_graph.py; stage118/ wide_graph.py and compare.py; stage117/ the
# modules they import. Only s121.json and s121.txt per group (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage121/job_s121.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
PY=python3.12
echo "$(date '+%F %T') stage 121 on $(hostname)"
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$A/stage115/upenn_plasma.csv" "$A/stage115/mmse.csv"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
V=$A/stage121/vendor
rm -rf "$V"
mkdir -p "$A/stage121"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$V" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$V:$D/stage121:$D/stage119:$D/stage118:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import spline_graph as SP; S = SP.S
assert SP.__file__.endswith('/stage121/spline_graph.py'), SP.__file__
assert all(m.__file__.endswith(n) for m, n in ((SP.SG, '/stage119/sink_graph.py'), (SP.C, '/stage118/compare.py'),
           (SP.SG.WG, '/stage118/wide_graph.py'), (SP.FG, '/stage117/full_graph.py'), (S, '/stage117/age_check.py'),
           (S.G, '/stage117/biomarker_graph.py'), (S.B, '/stage117/block_graph.py'))), 'stage 121 must import the copies'
print('modules from stage121, stage119, stage118 and stage117')"
for GROUP in charts refs c64 c256; do
    O=$A/stage121/$GROUP
    mkdir -p "$O/logs"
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
            reference=$A/stage117/graphs_117b.json
            ;;
        refs)
            add c16s2 "$A/stage90/c2/exports/adni_codebatch_predict1_c16_20k_s2.npz" \
                "$A/stage112/floors/adni_codebatch_predict1_c16_20k_s2.npz"
            add c20s42 "$A/stage90/c/exports/adni_codebatch_predict1_c20_20k_s42.npz" \
                "$A/stage112/floors/adni_codebatch_predict1_c20_20k_s42.npz"
            reference=$A/stage118/refs/graphs.json
            ;;
        c64 | c256)
            w=${GROUP#c}
            folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
            for s in 42 1 2; do
                name=adni_codebatch_predict1_c${w}_20k_s$s
                add "c${w}s$s" "$A/$folder/exports/$name.npz" "$A/stage118/floors/$name.npz"
            done
            reference=$A/stage118/$GROUP/graphs.json
            ;;
    esac
    echo "$(date '+%F %T') scoring $GROUP (${#codes[@]} codes)"
    $PY "$D/stage121/spline_graph.py" score "$O/s121.json" --group "$GROUP" --scans "$A/stage105/anchors.csv" \
        --manifest "$A/bank_n4_64/manifest.csv" --demographics "$A/stage112b/demographics.csv" \
        --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
        --codes "${codes[@]}" --floors "${floors[@]}" ${charts[@]:+--charts "${charts[@]}"} --jobs 30 \
        > "$O/logs/score.log" 2>&1
    $PY "$D/stage121/spline_graph.py" read "$O/s121.json" --summary "$O/s121.txt" --reference "$reference" > /dev/null
    grep -E "replica" "$O/s121.txt"
done
echo "$(date '+%F %T') stage 121 DONE"

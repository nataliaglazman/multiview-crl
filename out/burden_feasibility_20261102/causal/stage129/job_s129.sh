#!/bin/bash
# Stage 129 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 4 Dec about 15:58, before this code
# ran): the 64- and 256-unit codes reduced to 32 components per view (stage 118's reduction), charted with stage 90's
# adni_width.py chart (unchanged; six codes in parallel) at 14 and 17 units, then stage 126's analyses on each
# group and width. stage129/ holds chart_graph.py; stage126/ wide32.py; stage124/ ae_graph.py; stage121, 119, 118
# and 117 the modules they import. Reduced exports and charts stay in adni/stage129; only the s129*.json, s129*.txt
# and chart_*.json reports (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage129/job_s129.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage129
PY=python3.12
echo "$(date '+%F %T') stage 129 on $(hostname)"
TABLES=(--scans "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv"
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv"
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv")
V=$O/vendor
rm -rf "$V"
mkdir -p "$O/logs"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$V" "$D/stage115"/wheels/*.whl
GRAPH_PATH=$V:$D/stage129:$D/stage126:$D/stage124:$D/stage121:$D/stage119:$D/stage118:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=$GRAPH_PATH $PY -c "import chart_graph as CG; AG = CG.AG
assert CG.__file__.endswith('/stage129/chart_graph.py'), CG.__file__
assert all(m.__file__.endswith(n) for m, n in ((CG.W, '/stage126/wide32.py'), (AG, '/stage124/ae_graph.py'),
           (AG.SP, '/stage121/spline_graph.py'), (AG.SG, '/stage119/sink_graph.py'), (CG.WG, '/stage118/wide_graph.py'),
           (AG.S, '/stage117/age_check.py'), (AG.S.G, '/stage117/biomarker_graph.py'), (AG.A, '/stage112b/adni_anchors.py'))), \
    'stage 129 must import the copies'
print('modules from stage129, stage126, stage124, stage121, stage119, stage118, stage117 and stage112b')"
declare -A CODES FLOORS
LABELS=()
for w in 64 256; do
    folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
    for s in 42 1 2; do
        name=adni_codebatch_predict1_c${w}_20k_s$s
        CODES[c${w}s$s]=$A/$folder/exports/$name.npz
        FLOORS[c${w}s$s]=$A/stage118/floors/$name.npz
        for f in "${CODES[c${w}s$s]}" "${FLOORS[c${w}s$s]}"; do test -f "$f" || { echo "missing $f"; exit 1; }; done
        LABELS+=("c${w}s$s")
    done
done
echo "$(date '+%F %T') reducing to 32 components"
PYTHONPATH=$GRAPH_PATH $PY "$D/stage129/chart_graph.py" reduce "$O" \
    --codes $(for l in "${LABELS[@]}"; do echo "$l=${CODES[$l]}"; done)
echo "$(date '+%F %T') charting (adni_width.py chart, unchanged)"
for l in "${LABELS[@]}"; do
    OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 THREADS=5 PYTHONPATH=$D/stage90:$D:out/regional_pilot_20261028/shim:. \
        python "$D/stage90/adni_width.py" chart "$O/chart_$l.json" "$O/reduced/$l.npz" --agree-on unseen \
        --units 14 17 --save-units 14 17 > "$O/logs/chart_$l.log" 2>&1 &
done
wait
for l in "${LABELS[@]}"; do
    for u in 14 17; do
        test -f "$O/charts/${l}_u$u.npz" || { echo "missing chart ${l}_u$u: $(tail -3 "$O/logs/chart_$l.log")"; exit 1; }
    done
    tail -1 "$O/logs/chart_$l.log"
done
for GROUP in c64 c256; do
    w=${GROUP#c}
    for u in 14 17; do
        codes=() floors=() charts=()
        for s in 42 1 2; do
            l=c${w}s$s
            codes+=("$l=${CODES[$l]}")
            floors+=("$l=${FLOORS[$l]}")
            charts+=("$l=$O/charts/${l}_u$u.npz")
        done
        echo "$(date '+%F %T') ${GROUP} charted at $u units"
        PYTHONPATH=$GRAPH_PATH $PY "$D/stage129/chart_graph.py" score "$O" --group "$GROUP" --units "$u" "${TABLES[@]}" \
            --codes "${codes[@]}" --floors "${floors[@]}" --charts "${charts[@]}" --jobs 30 > "$O/logs/${GROUP}_u$u.log" 2>&1
    done
done
PYTHONPATH=$GRAPH_PATH $PY "$D/stage129/chart_graph.py" read "$O" --summary "$O/s129.txt" > /dev/null
grep -E "^   chart" "$O/s129.txt"
echo "$(date '+%F %T') stage 129 DONE"

#!/bin/bash
# Stage 126 inside one CPU-only Run:ai job (rules in HANDOFF section 6, written 4 Dec about 15:10, before this code
# ran): stages 118-124's biomarker analyses on the 64- and 256-unit codes with 32 shared directions instead of 14.
# stage126/ holds wide32.py; stage124/ ae_graph.py; stage121/ spline_graph.py; stage119/ sink_graph.py; stage118/
# wide_graph.py and compare.py; stage117/ the modules they import. Only the s126*.json and s126*.txt reports
# (aggregates) are meant to leave the cluster.
#   bash out/burden_feasibility_20261102/stage126/job_s126.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=out/burden_feasibility_20261102
A=$D/adni
O=$A/stage126
PY=python3.12
echo "$(date '+%F %T') stage 126 on $(hostname)"
TABLES=(--scans "$A/stage105/anchors.csv" --manifest "$A/bank_n4_64/manifest.csv"
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv"
        --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv")
for f in "$A/stage105/anchors.csv" "$A/bank_n4_64/manifest.csv" "$A/stage112b/demographics.csv" "$A/stage112b/apoe.csv" \
    "$A/stage115/upenn_plasma.csv" "$A/stage115/mmse.csv"; do
    test -f "$f" || { echo "missing $f"; exit 1; }
done
V=$O/vendor
rm -rf "$V"
mkdir -p "$O/logs"
$PY -m pip install --quiet --no-index --no-deps --disable-pip-version-check --target "$V" "$D/stage115"/wheels/*.whl
export PYTHONPATH=$V:$D/stage126:$D/stage124:$D/stage121:$D/stage119:$D/stage118:$D/stage117:$D/stage112b:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -c "import wide32 as W; AG = W.AG; S = AG.S
assert W.__file__.endswith('/stage126/wide32.py'), W.__file__
assert all(m.__file__.endswith(n) for m, n in ((AG, '/stage124/ae_graph.py'), (AG.SP, '/stage121/spline_graph.py'),
           (AG.SG, '/stage119/sink_graph.py'), (W.WG, '/stage118/wide_graph.py'), (AG.FG, '/stage117/full_graph.py'),
           (S, '/stage117/age_check.py'), (S.G, '/stage117/biomarker_graph.py'), (S.B, '/stage117/block_graph.py'),
           (AG.A, '/stage112b/adni_anchors.py'))), 'stage 126 must import the copies'
print('modules from stage126, stage124, stage121, stage119, stage118, stage117 and stage112b')"
for GROUP in c64 c256; do
    codes=()
    floors=()
    w=${GROUP#c}
    folder=$([ "$w" = 64 ] && echo stage109/c64 || echo stage114/c256)
    for s in 42 1 2; do
        name=adni_codebatch_predict1_c${w}_20k_s$s
        for f in "$A/$folder/exports/$name.npz" "$A/stage118/floors/$name.npz"; do test -f "$f" || { echo "missing $f"; exit 1; }; done
        codes+=("c${w}s$s=$A/$folder/exports/$name.npz")
        floors+=("c${w}s$s=$A/stage118/floors/$name.npz")
    done
    echo "$(date '+%F %T') $GROUP (${#codes[@]} codes)"
    $PY "$D/stage126/wide32.py" score "$O" --group "$GROUP" "${TABLES[@]}" --codes "${codes[@]}" \
        --floors "${floors[@]}" --jobs 30 > "$O/logs/$GROUP.log" 2>&1
done
$PY "$D/stage126/wide32.py" read "$O" --summary "$O/s126.txt" \
    --reference c64="$A/stage118/c64/graphs.json" c256="$A/stage118/c256/graphs.json" > /dev/null
grep -E "replica" "$O/s126.txt"
echo "$(date '+%F %T') stage 126 DONE"

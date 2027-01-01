#!/bin/bash
# Stage 369 (rules: causal/stage369/RULES.md): one CPU job on the cluster, nothing trained. submit369.sh puts this folder there and submits it.
# What is per person stays in the pod's own temporary folder and goes with the pod. adni/stage369/ gets numbers over people only, and the job refuses to finish if an output holds a subject ID.
# Always exits 0, because any other exit makes Run:ai start the pod again; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage369 T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') HIPPOCAMPUS FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
[ -e "$O/result.json" ] && stop "a result is there already"
check $D/stage369/hip369.py b1870721451f
check $D/stage369/count369.py 50e4b5f72e3a
check $D/stage360/core360.py 4b25e950a982
check $D/stage360/adni360.py 9a82afd7277b
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $A/stage112b/demographics.csv 143cb4c6fccb
check $A/stage112b/apoe.csv ab617cf2c3cd
check $A/stage173/tables/UCBERKELEY_AMY_6MM_10Dec2026.csv 177e839ba3cd
check $A/bank_n4_96/basis_t1.npz 314457446f11
check $A/bank_n4_96/basis_flair.npz 9ad5d8298e14
check $D/residual.py a77c6515dc4f
check $D/stage187/adni_anchors.py da8b2c4ebbc8
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage187/adni_confounding.py d63605f56b51
check $D/stage187/new_labels.py 44c450facc6a
check $D/stage187/own_parts.py 11daf0021267
check $D/stage187/shared_measures.py bc51d9a6b49d
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage317/plain317.py 86b931499eba
check $D/stage305/score305.py 2eef42049537
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage251/score251.py ed7f0c2d2c2e
check $D/stage90/panel_check.py 92e7c6423f08
export PYTHONPATH=$D/stage369:$D/stage360:$D/stage317:$D/stage305:$D/stage260:$D/stage251:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 369, hippocampus check, on $(hostname)"
last() { tail -n 1 "$1" | sed -E 's/[0-9]{3}_S_[0-9]{3,5}/(a subject)/g' | cut -c1-300; }
threads 4
python - <<'PY' || stop "a module comes from another place"
import importlib
for m, d in dict(adni360="stage360", core360="stage360", plain317="stage317", score305="stage305", score260="stage260", score251="stage251", code_to_code="stage187", adni_anchors="stage187", own_parts="stage187", panel_check="stage90").items():
    assert importlib.import_module(m).__file__.split("/")[-2] == d, m
PY
threads 16
python "$D/stage369/hip369.py" load "$T" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/load.log" 2>&1 \
    || stop "load: $(last "$O/logs/load.log")"
grep -E '^(LOADED|PACKED)' "$O/logs/load.log"
threads 1
python "$D/stage369/hip369.py" run "$T" "$T/result.json" --jobs "${JOBS:-16}" > "$O/logs/run.log" 2>&1 && grep -q '^RUN DONE' "$O/logs/run.log" || stop "run: $(last "$O/logs/run.log")"
echo "$(date '+%F %T') run done"
python "$D/stage369/count369.py" "$T" "$T/result.json" --jobs "${JOBS:-16}" --out "$T/count.txt" > "$O/logs/count.log" 2>&1 || stop "count: $(last "$O/logs/count.log")"
python "$D/stage369/hip369.py" rule "$T/result.json" --out "$T/rule.txt" > "$O/logs/rule.log" 2>&1 || stop "rule: $(last "$O/logs/rule.log")"
n=$(cat "$T/result.json" "$T/rule.txt" "$T/count.txt" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
cp "$T/rule.txt" "$T/count.txt" "$O/" && cp "$T/result.json" "$O/result.json"
echo "$(date '+%F %T') HIPPOCAMPUS DONE"

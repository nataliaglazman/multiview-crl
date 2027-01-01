#!/bin/bash
# Stage 360 (rules: causal/stage360/NOTES.md): one CPU job on the cluster, nothing trained. submit360.sh puts this folder there and submits it.
# What is per person stays in the pod's own temporary folder and goes with the pod. adni/stage360/ gets counts and shares over people only, and the job refuses to finish if an output holds a
# subject ID. Always exits 0, because any other exit makes Run:ai start the pod again; the last line says how it ended. A pod that is started again keeps the parts that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage360 T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') TWO GROUPS FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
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
export PYTHONPATH=$D/stage360:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
mkdir -p "$O/logs" "$O/parts"
echo "$(date '+%F %T') stage 360, two groups, on $(hostname)"
last() { tail -n 1 "$1" | sed -E 's/[0-9]{3}_S_[0-9]{3,5}/(a subject)/g' | cut -c1-300; }
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 python "$D/stage360/adni360.py" load "$T" --adni "$A" --bank2 "$A/bank_n4_96" --anchors "$A/stage105/anchors.csv" \
    --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/load.log" 2>&1 || stop "load: $(last "$O/logs/load.log")"
cat "$O/logs/load.log"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$D/stage360/adni360.py" run "$T" "$O/parts" --jobs "${JOBS:-16}" 2>&1 | tee "$O/logs/run.log"
grep -q '^RUN DONE' "$O/logs/run.log" || stop "run: $(last "$O/logs/run.log")"
python "$D/stage360/adni360.py" join "$O/result.json" "$O/parts" > "$O/logs/join.log" 2>&1 || stop "join: $(last "$O/logs/join.log")"
python "$D/stage360/adni360.py" rule "$O/result.json" --out "$O/rule.txt" > "$O/logs/rule.log" 2>&1 || stop "rule: $(last "$O/logs/rule.log")"
n=$(cat "$O/result.json" "$O/rule.txt" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') TWO GROUPS DONE"

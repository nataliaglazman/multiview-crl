#!/bin/bash
# Stage 362 (rules: causal/stage362/NOTES.md): one CPU job on the cluster, nothing trained. What is per person stays in the pod's own temporary folder and goes with the pod.
# adni/stage362/ gets numbers over people only, and the job refuses to finish if an output holds a subject ID. Always exits 0, because any other exit makes Run:ai start the pod again.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage362 T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') GRAPH CHECKS FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $D/stage362/graph362.py 0b5108705299
check $A/stage105/anchors.csv 9b483b2b54c1
check $A/stage138/freesurfer.csv c121d1fd11f4
check $A/bank_n4_64/manifest.csv 23f7a76184c5
check $A/stage112b/demographics.csv 143cb4c6fccb
check $D/stage187/adni_anchors.py da8b2c4ebbc8
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage187/shared_measures.py bc51d9a6b49d
export PYTHONPATH=$D/stage362:$D/stage187:$D/stage90:$D:out/regional_pilot_20261028/shim:.
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 362, graph checks, on $(hostname)"
last() { tail -n 1 "$1" | sed -E 's/[0-9]{3}_S_[0-9]{3,5}/(a subject)/g' | cut -c1-300; }
python "$D/stage362/graph362.py" load "$T" --adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" > "$O/logs/load.log" 2>&1 || stop "load: $(last "$O/logs/load.log")"
cat "$O/logs/load.log"
python "$D/stage362/graph362.py" run "$T" "$O/result.json" --jobs "${JOBS:-16}" > "$O/logs/run.log" 2>&1 || stop "run: $(last "$O/logs/run.log")"
grep -q '^RUN DONE' "$O/logs/run.log" || stop "run: $(last "$O/logs/run.log")"
python "$D/stage362/graph362.py" rule "$O/result.json" --out "$O/rule.txt" > "$O/logs/rule.log" 2>&1 || stop "rule: $(last "$O/logs/rule.log")"
n=$(cat "$O/result.json" "$O/rule.txt" "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true)
[ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') GRAPH CHECKS DONE"

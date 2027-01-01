#!/bin/bash
# Stage 377, one CPU job (rules: causal/stage377/NOTES.md): made-up codes first, then the parts without labels and 22 codes' reads, six at a time, then the join. Aggregates only.
# Always exits 0; the last line says how it ended. A new pod goes on from the kept parts.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage377 H=$D/stage377 L=$D/adni/stage377/logs
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
mkdir -p "$L" "$O/parts"
for pair in stage377/extra377.py:a915734eced3 adni/stage330/joined/F16_s42.npz:8e14e1679c13 adni/stage330/joined/F16_s1.npz:728fb4f9e34c adni/stage330/joined/F16_s2.npz:7fa6fdb5dec1 \
    adni/stage352/joined/Ap_s42.npz:ce88f95a1a57 stage305/score305.py:2eef42049537 stage294/core294.py:eba8b9efb0b5 stage291/score291.py:88d230a9a56a stage291/paired_inputs.py:fe4303e6d76e \
    stage281/score281.py:89e58ef37959 stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage251/score251.py:ed7f0c2d2c2e stage208/subfields208.py:107333f0ee06 \
    stage90/panel_check.py:92e7c6423f08 stage90/pool_check.py:2f8b736fe7ea residual.py:a77c6515dc4f stage187/adni_anchors.py:da8b2c4ebbc8 stage187/code_to_code.py:161ddf192cb7 \
    stage187/own_parts.py:11daf0021267 stage187/shared_measures.py:bc51d9a6b49d stage187/new_labels.py:44c450facc6a stage187/swap_tests.py:e37c6a4771c6 stage187/width.py:ffd8cc89842d \
    stage187/more_labels.py:d340517cffae stage187/measure_names.json:f77dc4947c20; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1 THREADS=$1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$H:$D/stage305:$D/stage294:$D/stage291:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D:out/regional_pilot_20261028/shim:.:$D/stage222
echo "$(date '+%F %T') START stage 377 on $(hostname)"
threads 4
for w in 1 2 3 4; do python "$H/extra377.py" madeup $w > "$L/madeup$w.log" 2>&1 & done
wait
for w in 1 2 3 4; do grep -q '^MADEUP PASSES' "$L/madeup$w.log" || stop "made-up $w: $(tail -n 1 "$L/madeup$w.log" | cut -c1-200)"; done
echo "$(date '+%F %T') made-up check passed"
if [ ! -s "$O/parts/structure.json" ]; then
    threads 24
    python "$H/extra377.py" structure "$O/parts/structure.json" --adni "$A" > "$L/structure.log" 2>&1 && grep -q '^STRUCTURE' "$L/structure.log" || stop "structure: $(tail -n 1 "$L/structure.log" | cut -c1-200)"
fi
echo "$(date '+%F %T') structure done"
threads 4
one() {
    [ -s "$O/parts/$1.json" ] && [ -s "$O/parts/$1.npy" ] && return 0
    python "$H/extra377.py" read "$O/parts" "$1" --adni "$A" --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
        --demographics "$A/stage112b/demographics.csv" --apoe "$A/stage112b/apoe.csv" --plasma "$A/stage115/upenn_plasma.csv" --mmse "$A/stage115/mmse.csv" \
        --tables146 "$A/stage146/tables" --tables173 "$A/stage173/tables" --ashs "$A/stage208/tables/ADNI_PICSLASHS_14Dec2026.csv" > "$L/read_$1.log" 2>&1
    echo "$(date '+%F %T') $1: $(tail -n 1 "$L/read_$1.log" | cut -c1-200)"
}
for c in $(python "$H/extra377.py" list); do
    while [ "$(jobs -rp | wc -l)" -ge 6 ]; do wait -n; done
    one "$c" &
done
wait
python "$H/extra377.py" join "$O/score.json" --parts "$O/parts" > "$L/join.log" 2>&1 && grep -q '^JOINED' "$L/join.log" || stop "join: $(tail -n 1 "$L/join.log" | cut -c1-200)"
for f in "$O/score.json" "$L"/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"

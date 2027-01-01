#!/bin/bash
# Stage 375, one CPU job (rules: causal/stage375/NOTES.md): made-up data first, then joins the saved codes, reads them in four processes, recounts. Aggregates only.
# Always exits 0; the last line says how it ended. A new pod goes on from the kept reads.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage375 H=$D/stage375 L=$D/adni/stage375/logs
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
mkdir -p "$L"
for pair in stage375/score375.py:1774bc6d70c7 stage375/recount375.py:e40a0ce6c26c stage330/maps330.npz:2b634e72aabc adni/stage212/parcels212.npz:9d7f0db99139 adni/stage256/simclr_box_features.npz:3baf0cde7a0f \
    adni/stage330/joined/F16_s42.npz:8e14e1679c13 adni/stage330/joined/F16_s1.npz:728fb4f9e34c adni/stage330/joined/F16_s2.npz:7fa6fdb5dec1 adni/stage330/joined/F64_s42.npz:ff7903d53ffa \
    adni/stage330/joined/F64at512_s42.npz:aa1cb5c536ef adni/stage330/joined/B64at512_s42.npz:62de79081eee \
    adni/stage305/joined/R512_s1.npz:09cadd78472d adni/stage305/joined/R512_s2.npz:07a93aa4d33b adni/stage305/joined/R512_s42.npz:f029bdc77ad7 stage317/plain317.py:86b931499eba stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f \
    stage260/score260.py:1b4d75bfdf3e stage187/own_parts.py:11daf0021267 stage187/adni_anchors.py:da8b2c4ebbc8 stage187/shared_measures.py:bc51d9a6b49d; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTHONPATH=$H:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START stage 375 on $(hostname)"
threads 16
python "$H/score375.py" madeup > "$L/madeup.log" 2>&1 && grep -q '^MADEUP PASSES' "$L/madeup.log" || stop "made-up data: $(tail -n 1 "$L/madeup.log" | cut -c1-200)"
grep '^made-up' "$L/madeup.log"
python "$H/score375.py" join "$A" "$D/stage330/maps330.npz" "$A/stage212/parcels212.npz" > "$L/join.log" 2>&1 && grep -q '^JOINED' "$L/join.log" || stop "join: $(tail -n 1 "$L/join.log" | cut -c1-200)"
cat "$L/join.log"
threads 4
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
for i in 0 1 2 3; do python "$H/score375.py" score "$O/score.json" "$A" --part "$i/4" "${tables[@]}" > "$L/read$i.log" 2>&1 & done
wait
echo "$(date '+%F %T') reads: $(cat "$L"/read?.log | grep -c '^read ')"
threads 16
python "$H/score375.py" score "$O/score.json" "$A" "${tables[@]}" > "$L/score.log" 2>&1 && grep -q '^SCORE' "$L/score.log" || stop "score: $(tail -n 1 "$L/score.log" | cut -c1-200)"
python "$H/recount375.py" kept "$A" "$O/kept.json" > "$L/kept.log" 2>&1 && grep '^KEPT' "$L/kept.log" || stop "recount: $(tail -n 1 "$L/kept.log" | cut -c1-200)"
python "$H/recount375.py" refit "$A" "$O/refit.json" "${tables[@]}" > "$L/refit.log" 2>&1 && grep -q '^REFIT' "$L/refit.log" || stop "refit: $(tail -n 1 "$L/refit.log" | cut -c1-200)"
for f in "$O"/{score,kept,refit}.json "$L"/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE scoring"

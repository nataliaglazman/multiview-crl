#!/bin/bash
# Stage 358, one CPU job, nothing trained (rules: causal/stage358/NOTES.md). Finds each region's lists (per-person files, which stay in adni/stage358), reads them beside the
# whole-brain code and the trained region codes in four processes, then writes the report. A pod that starts again goes on from the reads it has. Only group results go into
# adni/stage358/score.json; the job refuses if a file it hands back holds a subject ID. Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it
# ended.      bash out/burden_feasibility_20261102/stage358/job_lists.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage358 S=$D/stage358/lists358.py
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
E=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly
for pair in stage358/lists358.py:697616760576 stage358/depth342.py:7a5b74b667a2 stage317/plain317.py:86b931499eba stage305/score305.py:2eef42049537 stage305/geo16.npz:f5788588aaa9 \
    stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage288/score288.py:ad4a01d71ae4 stage187/own_parts.py:11daf0021267 stage187/adni_anchors.py:da8b2c4ebbc8 \
    stage187/shared_measures.py:bc51d9a6b49d stage187/width.py:ffd8cc89842d stage187/code_to_code.py:161ddf192cb7 \
    adni/stage317/codes/P32_s0.npz:598e9bc3ba63 adni/stage317/codes/image_s0.npz:b136692b7a7d \
    adni/stage305/joined/R512_s42.npz:f029bdc77ad7 adni/stage305/joined/R512_s1.npz:09cadd78472d adni/stage305/joined/R512_s2.npz:07a93aa4d33b \
    adni/stage272/exports_ckpt/${E}_s42_step8k.npz:29212ee9aaf6 adni/stage272/exports_ckpt/${E}_s1_step16k.npz:0dd3c0132ad9 adni/stage272/exports_ckpt/${E}_s2_step8k.npz:2de3e93819fb \
    adni/stage105/anchors.csv:9b483b2b54c1 adni/stage138/freesurfer.csv:c121d1fd11f4 adni/bank_n4_64/manifest.csv:23f7a76184c5; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$D/stage358:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
echo "$(date '+%F %T') stage 358 on $(hostname)"
threads 16
python -c "import core281, score260, score288, score305, plain317, depth342, lists358, own_parts, shared_measures, adni_anchors, code_to_code, width, panel_check
for m, s in ((core281, 281), (score260, 260), (score288, 288), (score305, 305), (plain317, 317), (depth342, 358), (lists358, 358), (own_parts, 187), (shared_measures, 187),
             (adni_anchors, 187), (code_to_code, 187), (width, 187)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
B=$O/logs/build_$(sha256sum "$S" | cut -c1-8).log  # one per version of the code
grep -qs '^BUILT' "$B" || python "$S" build "$A" "$D/stage305/geo16.npz" > "$B" 2>&1
grep -q '^BUILT' "$B" || stop "build: $(tail -n 1 "$B" | cut -c1-200)"
cat "$B"
tables=(--anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv")
threads 4
for i in 0 1 2 3; do python "$S" read "$A" --part "$i/4" "${tables[@]}" > "$O/logs/read$i.log" 2>&1 & done
wait
for i in 0 1 2 3; do grep -q '^READ' "$O/logs/read$i.log" || echo "part $i did not finish: $(tail -n 1 "$O/logs/read$i.log" | cut -c1-160)"; done
echo "$(date '+%F %T') reads done"
threads 16
python "$S" score "$O/score.json" "$A" "${tables[@]}" > "$O/logs/score.log" 2>&1 && grep -q '^SCORE' "$O/logs/score.log" \
    || stop "score: $(tail -n 1 "$O/logs/score.log" | cut -c1-200)"
grep -E '^(whole|own|SCORE)' "$O/logs/score.log" | cut -c1-600
for f in "$O/score.json" "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"

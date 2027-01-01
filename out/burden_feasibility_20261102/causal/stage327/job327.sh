#!/bin/bash
# Stage 327 (rules: causal/stage327/NOTES.md): one CPU job inside Run:ai on stage 319's saved checkpoints. No training.
#   bash out/burden_feasibility_20261102/stage327/job327.sh
# The codes (per person) stay in adni/stage327/codes; adni/stage327/out holds totals only, and the job refuses if anything
# there or in its logs holds a subject ID. If Run:ai moves the job, it continues from the finished codes. Always exits 0; its
# last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S327_ADNI:-$D/adni}; O=$A/stage327 T=$A/stage319
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage327/codes327.py:f04339daa955 stage327/score327.py:73f93804fce6 stage327/rates.csv:30bd35afdd5e \
    stage319/pair319.py:d8373d9b4870 stage319/score319.py:d53c3f518c26 stage228/warm.py:9a37181e57fe \
    stage228/export228.py:e39d2e2c8bc3 stage90/adni_width.py:04369a9e05ec stage90/panel_check.py:92e7c6423f08 \
    stage187/recross.py:857090ee660a stage187/verify.py:2a21e3adeca0 stage187/both_views.py:e936a4107855 \
    stage187/width.py:ffd8cc89842d stage187/own_parts.py:11daf0021267 stage187/adni_anchors.py:da8b2c4ebbc8 \
    stage187/shared_measures.py:bc51d9a6b49d stage187/code_to_code.py:161ddf192cb7 code_audit.py:c969414df558 \
    residual.py:a77c6515dc4f; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
W=${S327_WORKERS:-8} C=${S327_CORES:-16}
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$((C / W)) OPENBLAS_NUM_THREADS=$((C / W)) MKL_NUM_THREADS=$((C / W))
SHIM=out/regional_pilot_20261028/shim
mkdir -p "$O/logs" "$O/out"
echo "$(date '+%F %T') stage 327 on $(hostname), $(env -u OMP_NUM_THREADS nproc) CPUs seen"
PYTHONPATH=$D/stage327:$D/stage319:$D/stage228:$D/stage90:$D:$SHIM:. python "$D/stage327/codes327.py" "$O/codes" --runs "$A/runs" \
    --bank "${S327_BANK:-$A/bank_n4_96}" --far "${S327_FAR:-$T/visits}" --near "$O/near" --workers "$W" --threads $((C / W)) \
    >> "$O/logs/codes.log" 2>&1 && grep -q '^CODES' "$O/logs/codes.log" || stop "codes: $(tail -n 1 "$O/logs/codes.log" | cut -c1-200)"
echo "$(date '+%F %T') $(grep '^CODES' "$O/logs/codes.log" | tail -n 1)"
[ "${S327_CODES_ONLY:-0}" = 1 ] && { echo "$(date '+%F %T') JOB DONE (codes only)"; exit 0; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$D/stage327:$D/stage319:$D/stage251:$D/stage187:$D/stage90:$D:$SHIM:.
python -c "import recross, own_parts, adni_anchors, shared_measures, code_to_code, verify, panel_check, score319
for m, s in ((recross, 187), (own_parts, 187), (adni_anchors, 187), (shared_measures, 187), (code_to_code, 187), (verify, 187), (panel_check, 90), (score319, 319)):
    assert f'/stage{s}/' in m.__file__, m.__file__" || stop "a module comes from another stage"
python "$D/stage327/score327.py" "$O/out" --codes "$O/codes" --bank2 "$A/bank_n4_96" --far "$T/visits" --near "$O/near" \
    --anchors "$A/stage105/anchors.csv" --freesurfer "$A/stage138/freesurfer.csv" --manifest "$A/bank_n4_64/manifest.csv" \
    --rates "$D/stage327/rates.csv" --exports319 "$T/exports" --curves319 "$T/curves" --score319 "$T/score.json" --workers "$C" \
    > "$O/logs/score.log" 2>&1 && grep -q '^SCORE' "$O/logs/score.log" || stop "score: $(tail -n 1 "$O/logs/score.log" | cut -c1-200)"
grep '^SCORE' "$O/logs/score.log"
python - "$O/out/reads.npz" > "$O/logs/strings.log" <<'EOT' || stop "the totals cannot be opened"
import sys, numpy as np
z = np.load(sys.argv[1])
for k in z.files:
    print(k, z[k].shape, " ".join(z[k].astype(str)) if z[k].dtype.kind in "US" else "")
EOT
for f in "$O/out/gates.json" "$O"/logs/*.log; do
    if grep -qaE '[0-9]{3}_S_[0-9]{3,5}' "$f"; then stop "$f holds a subject ID"; fi
done
echo "$(date '+%F %T') JOB DONE"

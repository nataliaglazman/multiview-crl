#!/bin/bash
# Stage 422 part B: the small matches' cross-reading on one graphics card (minutes): the lined-up network read on the current scans, stage 421's read on the lined-up ones; links to the two codes that are there.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage422 O=$D/adni/stage422 LIMIT=1200
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet train.sha256) || stop "changed files"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 THREADS=8 PYTHONWARNINGS=ignore
T=codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s42
echo "$(date '+%F %T') START stage 422 cross-reading on $(hostname)"
[ -e "$A/stage421aligned/DONE_s42" ] && [ -e "$A/stage421/DONE_s42" ] || stop "a small-match network is not done"
export_one() {  # RUN BANK NAME
    local f=$O/exports/$3.npz c=$O/ckpt/$3
    python "$H/good422.py" "$f" 20000 2> /dev/null && return
    rm -f "$f"; mkdir -p "$c"
    python "$H/check422.py" point "$A/runs/$1/report.json" "$A/$2" "$c/report.json"
    ln -sfn "$(realpath "$A/runs/$1")/model_20000.pt" "$c/model.pt"
    PYTHONPATH=$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:. timeout $((LIMIT - SECONDS)) python "$D/stage276/export276.py" "$O/exports" "$c" >> "$O/logs/export_small.log" 2>&1
    python "$H/good422.py" "$f" 20000 || stop "no good codes: $3: $(tail -n 1 "$O/logs/export_small.log" | cut -c1-200)"
}
export_one adni_n4_192aligned_$T bank_n4_192 small_lined_on_current
export_one adni_n4_192_$T bank_n4_192_aligned small_current_on_lined
ln -sfn "$(realpath "$A/stage421aligned/exports/adni_n4_192aligned_${T}_step20000.npz")" "$O/exports/small_lined_on_lined.npz"
ln -sfn "$(realpath "$A/stage421/exports/adni_n4_192_${T}_step20000.npz")" "$O/exports/small_current_on_current.npz"
for x in small_lined_on_lined small_current_on_current; do python "$H/good422.py" "$O/exports/$x.npz" 20000 || stop "no good codes: $x"; done
[ "$(grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/export_small.log")" = 0 ] || stop "the log holds a subject ID"
echo "$(date '+%F %T') JOB DONE cross-reading, $SECONDS s of graphics card"

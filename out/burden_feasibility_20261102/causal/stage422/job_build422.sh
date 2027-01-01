#!/bin/bash
# Stage 422 part A (rules: causal/stage422/NOTES.md): one CPU job; builds adni/bank_n4_192_aligned beside bank_n4_192, then its checks. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102 A=$D/adni H=$D/stage422 O=$D/adni/stage422 W=/nfs/home/nglazman/data
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet build.sha256) || stop "changed files"
(cd "$D/stage402" && sha256sum -c --quiet train.sha256) && (cd "$D/stage402/why" && sha256sum -c --quiet why.sha256) || stop "stage 402's files changed"
export PYTHONUSERBASE=/nfs/home/nglazman/.pyuser/py312 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S=$D:out/regional_pilot_20261028/shim:.
F=(--once "$W/ADNI_flair_on_t1_once_cut" --aligned "$W/ADNI_flair_on_t1" --original "$W/ADNI_stripped_masks" --labels /nfs/home/nglazman/nmpevqvae/labels_cleaned_3class_demog.csv --out "$O" --workers 30)
mkdir -p "$O"
exec 9> "$O/job.lock"; flock -n 9 || stop "another start of this job is running"
echo "$(date '+%F %T') START stage 422 part A on $(hostname)"
[ -s "$O/bank.json" ] || PYTHONPATH=$H:$S python "$H/build422.py" build "$A" "${F[@]}" || stop "build"
[ -s "$O/offsets.json" ] || PYTHONPATH=$H:$S python "$H/build422.py" offsets "$A" "${F[@]}" || stop "offsets"
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1
[ -s "$O/agree.json" ] || PYTHONPATH=$H:$D/stage402/why:$D/stage402:$D/stage276:$D/stage90:$S python "$H/agree422.py" "$A" --out "$O" || stop "agree"
if grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$O"/*.json; then stop "a report holds a subject ID"; fi
echo "$(date '+%F %T') JOB DONE stage 422 part A"

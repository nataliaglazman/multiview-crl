#!/bin/bash
# Stage 388, second version: ONE CPU job (rules: RULES-2.md, program: check2.py, both frozen). Averages and intervals only. The codes file lives in the pod's own temporary folder and is deleted at the end.
# Always exits 0; the last line of the log says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage388v2 H=$D/stage388/version-2
T=$(mktemp -d); chmod 700 "$T"; trap 'rm -rf "$T"' EXIT
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ -s "$O/out.json" ] && { echo "$(date '+%F %T') JOB DONE (it was done before)"; exit 0; }
(cd "$H" && sha256sum -c --quiet sent2.sha256) || stop "a file is not the frozen one"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
[ -e "$O/STARTED" ] && stop "it was started before (a moved pod?) and is not run twice"; touch "$O/STARTED"
echo "$(date '+%F %T') START stage 388 version 2 on $(hostname)"
python "$H/load2.py" "$A" "$H/files388.json" "$T/codes.npz" 2>&1 || stop "the loader"
timeout 2400 python "$H/check2.py" real "$T/codes.npz" "$T/out.json" 2>&1 || stop "check2.py"
rm -f "$T/codes.npz"
grep -qE '[0-9]{3}_S_[0-9]{3,5}' "$T/out.json" && stop "the output holds a subject ID"
cp "$T/out.json" "$O/out.json" || stop "not saved"
echo "$(date '+%F %T') JOB DONE"

#!/bin/bash
# Stage 368, one CPU job before training (rules: causal/stage368/NOTES.md): cuts regions g02, g06, g09 and g10 out of the 1 mm AMIGO
# scans into adni/stage368/boxes (per-person data: it stays there) and does check 3. Always exits 0; the last line says how it ended.
#   bash out/burden_feasibility_20261102/stage368/job_cut.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni O=$D/adni/stage368
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ -e "$O/DONE_cut" ] && { echo "$(date '+%F %T') JOB DONE cut (before this start)"; exit 0; }
[ "$(sha256sum "$D/stage276/recorded.env" | cut -c1-12)" = 9272848b5816 ] || stop "stage 276's checksums are not the recorded ones"
source "$D/stage276/recorded.env"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$O"/{boxes,logs}
echo "$(date '+%F %T') START stage 368's cut on $(hostname)"
PYTHONPATH=$D/stage276:$D/stage90:$D:out/regional_pilot_20261028/shim:. python "$D/stage368/window368.py" cut "$O/boxes" "$A/stage276/extra192" \
    "$A/stage246/extra/bank" "$A/stage276/extra_keep.npy" "$X1_DIGEST" "$X2_DIGEST" "$KEEP_SHA" > "$O/logs/cut.log" 2>&1
grep -E '^(the extra|g[0-9]|CUT)' "$O/logs/cut.log"
grep -q '^CUT AMIGO: 8 files' "$O/logs/cut.log" || stop "$(tail -n 1 "$O/logs/cut.log" | cut -c1-200)"
du -sh "$O/boxes" | cut -f1 > "$O/DONE_cut"
echo "$(date '+%F %T') JOB DONE cut, $(cat "$O/DONE_cut")"

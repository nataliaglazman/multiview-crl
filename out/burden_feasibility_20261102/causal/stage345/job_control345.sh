#!/bin/bash
# Stage 345, a check added after its result: one CPU job, nothing is trained (control345.py). It exports seed 42's four networks at their stopping points once more, on stage
# 330's cuts WITHOUT the spots, and reads the codes. Writes adni/stage345/control/: group results; the codes stay on the cluster. Always exits 0; the last line says how it ended.
#   bash out/burden_feasibility_20261102/stage345/job_control345.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage345 S=$D/stage345 C=$D/adni/stage345/control
SHIM=out/regional_pilot_20261028/shim:.
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
eval "$(grep -E '^check [A-Za-z0-9_./]+ [0-9a-f]{12}$' $S/job_score345.sh)"  # the files of the scoring
check $D/stage330/window330.py 4ae52d88c660
check $D/stage228/export228.py e39d2e2c8bc3
check $S/control345.py 47b9154f3cb8
[ -e "$C/DONE_control" ] && { echo "$(date '+%F %T') JOB DONE control (before this start)"; exit 0; }
[ -e "$O/DONE_score" ] || stop "the networks are not scored"
echo "$(date '+%F %T') START stage 345, the control, on $(hostname)"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore CUDA_VISIBLE_DEVICES=
READ=$S:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:$SHIM
mkdir -p "$C/exports" "$C/logs"
list=$(PYTHONPATH=$READ python $S/control345.py list) || stop "no list of networks"
[ "$(wc -l <<< "$list")" = 4 ] || stop "$(wc -l <<< "$list") networks instead of 4"
one() {  # RUN ARM CONDITION
    local k f
    k=$(cat "$O/DONE_$3") || return 1
    f=$O/ckpt/$1_step$(printf %05d "$k")
    [ -e "$f/model.pt" ] && [ -e "$f/report.json" ] || { echo "no checkpoint $f"; return 1; }
    [ -e "$C/exports/$(basename "$f").npz" ] && return 0
    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=$D/stage228:$D/stage90:$D:$SHIM python "$D/stage330/window330.py" export "$2" g02 "$A/stage330/boxes" "$C/exports" "$f" > "$C/logs/export_$3.log" 2>&1 \
        && [ -e "$C/exports/$(basename "$f").npz" ]
}
pids=()
while read -r run arm c; do one "$run" "$arm" "$c" & pids+=($!); done <<< "$list"
for p in "${pids[@]}"; do wait "$p" || stop "an export: $(tail -qn 1 "$C"/logs/export_*.log | cut -c1-200 | tr '\n' '|')"; done
echo "$(date '+%F %T') the scans without the spots are exported"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$READ python $S/control345.py check "$C/control.json" --adni $A --clean "$C/exports" > "$C/control.txt" 2> "$C/logs/control.log" || stop "the reads: $(tail -n 1 "$C/logs/control.log" | cut -c1-200)"
[ "$(cat "$C/control.json" "$C/control.txt" "$C"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
cat "$C/control.txt"
touch "$C/DONE_control"
echo "$(date '+%F %T') JOB DONE control"

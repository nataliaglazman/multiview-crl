#!/bin/bash
# Stage 330, one CPU job before any training (rules: causal/stage330/NOTES.md): cuts the 16 + 64 regions out of the 1 mm
# scans once, so that 160 runs need not each read the whole bank from the shared disk. 480 files, about 79 GB, in
# adni/stage330/boxes (per-person data: it stays there, and is deleted when the stage ends). Always exits 0; the last line
# says how it ended. S330_* redirect a test on made-up scans; no job sets them.
#   bash out/burden_feasibility_20261102/stage330/job_cut.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=${S330_ADNI:-$D/adni} BANK=${S330_BANK:-$D/adni/bank_n4_192}
O=$A/stage330 S=$D/stage330/window330.py
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ "$(sha256sum "$S" | cut -c1-12)" = 4ae52d88c660 ] || stop "window330.py is not 4ae52d88c660"
[ -e "$O/DONE_cut" ] && { echo "$(date '+%F %T') JOB DONE cut (before this start)"; exit 0; }
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$O"/{boxes,logs}
echo "$(date '+%F %T') START stage 330's cut on $(hostname)"
for v in t1 flair; do
    for s in train val test; do python "$S" cut "$O/boxes" "$BANK" "$s" "$v" > "$O/logs/cut_${s}_$v.log" 2>&1 & done
done
wait
for v in t1 flair; do
    for s in train val test; do
        grep -q "^CUT $s $v: 80 regions" "$O/logs/cut_${s}_$v.log" || stop "$s $v: $(tail -n 1 "$O/logs/cut_${s}_$v.log" | cut -c1-200)"
    done
done
n=$(ls "$O"/boxes/*.npy | wc -l)
[ "$n" = 480 ] && ! ls "$O"/boxes/*.part > /dev/null 2>&1 || stop "$n files, or an unfinished one"
du -sh "$O/boxes" | cut -f1 > "$O/DONE_cut"
echo "$(date '+%F %T') JOB DONE cut, 480 files, $(cat "$O/DONE_cut")"

#!/bin/bash
# Stage 477 (RULES.md, "Described"), without a graphics card, nothing trained: the 253 measures from the same codes, and the amounts and measures after NP.   bash out/burden_feasibility_20261102/stage477/job_more477_2.sh
# Second version, 30 Dec: more477_2.py averages the 253 measures as the paper does; the first version's codes of changed scans are used again.
# Only after every run has ended. Always exits 0; the last line says how it ended. A pod that is started again keeps the pieces that are done. Files with a row a person stay on the cluster.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage477 O=$D/adni/stage477
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
[ -e "$O/DONE_more2" ] && { echo "$(date '+%F %T') JOB DONE more2 (done before this start)"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen_5.sha256) || stop "a frozen file changed"
for pair in stage355/spots355.py:c69f6529f12f stage345/score345.py:50ed14697e87 stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 stage330/window330.py:4ae52d88c660 stage305/score305.py:2eef42049537 stage281/core281.py:f670bf5e227f \
    stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage187/adni_anchors.py:da8b2c4ebbc8 stage384/read384.py:1a04d9eb9c43 stage384/export384.py:45f8d9f841ec stage304/quick/bias304.py:cc98d4b877ca stage420/warm.py:554f7c5bbcae; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
[ -n "${S477_TRIAL:-}" ] || [ "$(sha256sum "$A/stage384/local/people.npz" | cut -c1-12)" = ed14c1d7d228 ] || stop "other people or measures"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 A O H
export PYTHONPATH=$H:$D/stage420:$D/stage384:$D/stage304/quick:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,more,more2}
echo "$(date '+%F %T') START stage 477, described, on $(hostname)"
runs=$(cd "$O" && ls DONE_[ABCD][123] | sed 's/DONE_//' | xargs)
[ -n "${S477_TRIAL:-}" ] || for t in A1 A2 A3 B1 B2 B3; do [[ " $runs " == *" $t "* ]] || stop "$t is not done"; done
usual=${S477_USUAL:-U1 U2 U3} known=${S477_KNOWN:-NA42 NA1 NA2}
copy() { [ -e "$O/more/copies_$1_$2.npy" ] || OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$H/more477_2.py" copies "$1" "$2" "$O" --adni "$A" > "$O/logs/copies_$1_$2.log" 2>&1; }
one() { [ -e "$O/more2/$1.npz" ] || OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 python "$H/more477_2.py" read "$1" "$O" --adni "$A" > "$O/logs/more2_$1.log" 2>&1; }
export -f copy one
for t in $runs $usual NA42; do echo "$t 0"; echo "$t 1"; done | xargs -n 2 -P "${S477_SIDE:-20}" bash -c 'copy "$1" "$2"' _
for t in $runs $usual NA42; do for v in 0 1; do [ -e "$O/more/copies_${t}_$v.npy" ] || stop "copies $t $v: $(tail -n 1 "$O/logs/copies_${t}_$v.log" | cut -c1-200)"; done; done
echo "$(date '+%F %T') the changed scans are coded"
for t in $runs $usual $known; do echo "$t"; done | xargs -n 1 -P "${S477_READERS:-8}" bash -c 'one "$1"' _
for t in $runs $usual $known; do [ -e "$O/more2/$t.npz" ] || stop "read $t: $(tail -n 1 "$O/logs/more2_$t.log" | cut -c1-200)"; done
echo "$(date '+%F %T') the measures are read"
for ((n = 0; n < 270; n++)); do [ -e "$O/DONE_read" ] && break; sleep 20; done   # the table shows the main reading's numbers beside these
[ -e "$O/DONE_read" ] || stop "the main reading has not ended well"
python "$H/more477_2.py" table "$O" --adni "$A" > "$O/logs/more2_table.log" 2>&1
ids='[0-9]{3}_S_[0-9]{3,5}'
[ "$(cat "$O"/more2.* "$O"/logs/more2_*.log "$O"/logs/copies_*.log | grep -a -c -E "$ids")" = 0 ] || stop "an output holds a subject ID"
[ "$(tail -n 1 "$O/logs/more2_table.log")" = "MORE DONE" ] || { [ -e "$O/more2.txt" ] && head -n 4 "$O/more2.txt"; stop "table: $(tail -n 1 "$O/logs/more2_table.log" | cut -c1-200)"; }
touch "$O/DONE_more2"; echo "$(date '+%F %T') JOB DONE more2"

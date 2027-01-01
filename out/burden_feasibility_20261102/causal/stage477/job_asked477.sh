#!/bin/bash
# Stage 477 (rules: RULES.md), step 1, processor job: the patterns that the tasks ask for, learned on the scans with 32 spots, and what can be read from them. No graphics card, nothing trained.
#   bash out/burden_feasibility_20261102/stage477/job_asked477.sh
# Files with a row a person stay in adni/stage477. Always exits 0; the last line says how it ended. A pod that starts again keeps the pieces that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni H=$D/stage477 L1=$D/stage418p O=$D/adni/stage477
say() { echo "$(date '+%F %T') $*"; }
stop() { say "JOB FAILED: $*"; exit 0; }
clean() { [ "$(cat "$O"/asked.* "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"; }
mkdir -p "$O"/{logs,arms,numbers,spots,clean} || stop "no folder"
[ -e "$O/DONE_asked" ] && { say "JOB DONE asked (done before this start)"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen_1.sha256) || stop "a frozen file changed"
(cd "$L1" && sha256sum -c --quiet frozen_p.sha256) || stop "a file of the paper's task changed"
for pair in stage409b/layers409.py:bcf613529532 stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
(cd "$A/stage355" && grep " bank_spots32/" ../../stage364/banks.sha256 | sha256sum --check --quiet --strict) > /dev/null 2>&1 || stop "the scans are not stage 364's"
(cd "$A/stage418p" && sha256sum -c --quiet targets_local.npz.sha256) || stop "the paper's targets changed"
ln -sfn ../../stage355/bank_spots32 "$O/spots/bank_n4_96"; ln -sfn ../../bank_n4_96 "$O/clean/bank_n4_96"
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 S409_PROCS=${S409_PROCS:-14}
export PYTHONPATH=$H:$L1:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
threads() { export OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
say "START stage 477, step 1, on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
make() { # FILE LOG COMMAND...
    local f=$1 log=$2; shift 2
    (cd "$O" && sha256sum -c --quiet "$f.sha256" 2> /dev/null) && return 0
    timeout -k 10 7200 python "$@" --out "$O/$f" > "$O/logs/$log.log" 2>&1 && grep -q "^TARGETS DONE" "$O/logs/$log.log" || return 1
    (cd "$O" && sha256sum "$f" > "$f.sha256")
}
threads "${S477_THREADS:-5}"
S418_PATTERNS=${S477_LOCAL:-256} make targets_local.npz make_local "$L1/targets418.py" local --adni "$O/spots" & a=$!
make targets_levels.npz make_levels "$H/targets477.py" --adni "$O/spots" & b=$!
make targets_levels_clean.npz make_levels_clean "$H/targets477.py" --adni "$O/clean" & c=$!
wait $a || stop "local: $(tail -n 1 "$O/logs/make_local.log" | cut -c1-250)"
wait $b || stop "levels: $(tail -n 1 "$O/logs/make_levels.log" | cut -c1-250)"
wait $c || stop "levels, no spots: $(tail -n 1 "$O/logs/make_levels_clean.log" | cut -c1-250)"
clean; say "the patterns are learned: $(grep -h '"kind"' "$O"/logs/make_*.log | sed 's/.*lowest r": \([0-9.]*\).*lowest r": \([0-9.]*\).*/lowest r \1, \2/' | tr '\n' ';')"
threads 2; N=${S477_PARTS:-4}
for v in 0 1; do for ((i = 0; i < N; i++)); do python "$H/asked477.py" moved "$O" --adni "$A" --view $v --part "$i/$N" > "$O/logs/moved_${v}_$i.log" 2>&1 & done; done; wait
for v in 0 1; do for ((i = 0; i < N; i++)); do grep -q "^MOVED" "$O/logs/moved_${v}_$i.log" || stop "moved $v $i: $(tail -n 1 "$O/logs/moved_${v}_$i.log" | cut -c1-250)"; done; done
clean; say "the moved scans' numbers are made"
threads 1
python "$H/asked477.py" read "$O" --adni "$A" > "$O/logs/read.log" 2>&1 && grep -q "^READ DONE" "$O/logs/read.log" || stop "read: $(tail -n 1 "$O/logs/read.log" | cut -c1-250)"
python "$H/asked477.py" result "$O" --adni "$A" > "$O/logs/result.log" 2>&1 || stop "result: $(tail -n 1 "$O/logs/result.log" | cut -c1-250)"
clean; cat "$O/asked.txt"
grep -q "^CHECKS PASS" "$O/asked.txt" || stop "a check does not pass"
touch "$O/DONE_asked"; say "JOB DONE asked"

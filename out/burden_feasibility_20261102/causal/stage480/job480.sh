#!/bin/bash
# Stage 480 (rules: RULES.md), ONE processor job: saved codes, nothing trained.   bash out/burden_feasibility_20261102/stage480/job480.sh
# Files with a row a person (errors, no codes) stay in adni/stage480. Always exits 0; the last line says how it ended. A pod that starts again keeps the parts that are done.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage480 O=$D/adni/stage480 V=$D/stage388/version-2
say() { echo "$(date '+%F %T') $*"; }
stop() { say "JOB FAILED: $*"; exit 0; }
mkdir -p "$O"/{logs,parts,again} || stop "no folder"
[ -e "$O/DONE" ] && { say "JOB DONE (done before this start)"; exit 0; }
(cd "$H" && sha256sum -c --quiet sent.sha256) || stop "a frozen file changed"
[ "$(sha256sum "$V/check2.py" | cut -c1-12)" = 94cd08b6fbe5 ] || stop "check2.py is not stage 388's"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$H:$V
say "START stage 480 on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12)"
side=${S480_SIDE:-8}
run() { # LOG COMMAND...
    local log=$O/logs/$1.log; shift
    timeout 5400 python "$@" > "$log" 2>&1
}
export -f run; export O
printf '%s\n' "read_00 $H/share480.py read $A $O 0 0" "read_01 $H/share480.py read $A $O 0 1" "read_10 $H/share480.py read $A $O 1 0" "read_11 $H/share480.py read $A $O 1 1" "read_20 $H/share480.py read $A $O 2 0" "read_21 $H/share480.py read $A $O 2 1" \
    "mixed_0 $H/share480.py mixed $A $O 0" "mixed_1 $H/share480.py mixed $A $O 1" | xargs -P "$side" -I{} bash -c 'run {}'
for f in "$O"/logs/{read,mixed}_*.log; do grep -q "^READ" "$f" || stop "$(basename "$f"): $(tail -n 1 "$f" | cut -c1-250)"; done
[ "$(ls "$O"/parts/{00,01,10,11,20,21,mixed0,mixed1}.npz 2> /dev/null | wc -l)" = 8 ] || stop "a part is missing"
say "all codes are read"
python "$H/share480.py" result "$O" "$H/saved388.json" > "$O/logs/result.log" 2>&1 || stop "result: $(tail -n 1 "$O/logs/result.log" | cut -c1-250)"
grep -q '^NOTHING IS READ' "$O/logs/result.log" && { cat "$O/logs/result.log"; stop "a check does not pass"; }
printf '%s\n' "again_00 $H/recount480.py read $A $O 0 0" "again_01 $H/recount480.py read $A $O 0 1" "again_10 $H/recount480.py read $A $O 1 0" "again_11 $H/recount480.py read $A $O 1 1" "again_20 $H/recount480.py read $A $O 2 0" "again_21 $H/recount480.py read $A $O 2 1" | xargs -P "$side" -I{} bash -c 'run {}'
for f in "$O"/logs/again_*.log; do grep -q "^COUNTED" "$f" || stop "$(basename "$f"): $(tail -n 1 "$f" | cut -c1-250)"; done
python "$H/recount480.py" compare "$O" > "$O/logs/compare.log" 2>&1 || stop "compare: $(tail -n 1 "$O/logs/compare.log" | cut -c1-250)"
[ "$(cat "$O"/result.* "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
cat "$O/logs/compare.log"
[ "$(tail -n 1 "$O/logs/compare.log")" = 'RECOUNT AGREES' ] || stop "the second program does not agree"
touch "$O/DONE"; say "JOB DONE"

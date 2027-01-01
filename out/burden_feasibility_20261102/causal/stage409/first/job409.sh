#!/bin/bash
# Stage 409 (rules: causal/stage409/RULES.md), the one GPU job: 32 drawn ADNI spots in the layers before the code. Nothing is trained.   bash out/burden_feasibility_20261102/stage409/job409.sh
# Files with one row a person stay in adni/stage409 on the cluster. Always exits 0; the last line says how it ended. A pod that Run:ai moves goes on with the arms that are saved,
# and the seconds of all pods together count towards the 55 minutes.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
export D=out/burden_feasibility_20261102
export A=$D/adni O=$D/adni/stage409 H=$D/stage409
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
mkdir -p "$O/logs" "$O/hidden" || stop "no folder"
[ -e "$O/DONE" ] && { echo "$(date '+%F %T') JOB DONE (before this start)"; exit 0; }
[ -e "$O/STOP" ] && stop "stopped before: $(cat "$O/STOP")"
stop() { echo "$*" > "$O/STOP"; echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
MOST=${S409_MOST:-3300}
used() { awk '{s += $1} END {print s + 0}' "$O/seconds" 2> /dev/null || echo 0; }
( while kill -0 $$ 2> /dev/null; do sleep 10; echo 10 >> "$O/seconds"; done ) &
clock=$!; trap 'kill $clock 2> /dev/null' EXIT
left() { echo $((MOST - $(used) - $1)); }
(($(left 300) > 0)) || stop "the time is used up"
(cd "$H" && sha256sum -c --quiet frozen.sha256) || stop "a frozen file of stage 409 changed"
for pair in stage90/panel_check.py:92e7c6423f08 stage384/read384.py:1a04d9eb9c43 stage355/spots355.py:c69f6529f12f stage340/spot340.py:3c23bb5a72d7 stage343/spots343.py:88c5921f8e9f \
    stage330/window330.py:4ae52d88c660 stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7 stage364/banks.sha256:d1ec770d34d4; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
(cd "$A/stage355" && sha256sum -c --quiet "../../stage364/banks.sha256") || stop "C1: the scans are not stage 364's"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000
export PYTHONPATH=$H:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage384:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START stage 409 on $(hostname); rules sha256 $(sha256sum "$H/RULES.md" | cut -c1-12); $(used) s used before"
python - <<'END' || stop "a module comes from another place"
import importlib

for m in ("spots355:stage355", "spot340:stage340", "read384:stage384", "score260:stage260", "code_to_code:stage187", "panel_check:stage90"):
    m, d = m.split(":")
    f = importlib.import_module(m).__file__
    assert f.split("/")[-2] == d, (m, f)
END
[ -n "${S409_TRAIN:-}" ] || { nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python -c 'import torch; assert torch.cuda.is_available()' || stop "no GPU"; }
why() { tail -n 1 "$1" | cut -c1-250; }
[ -e "$O/QUICK" ] || { timeout "$(left 300)" python "$H/layers409.py" quick --adni "$A" --out "$O" > "$O/logs/quick.log" 2>&1; grep -q "QUICK DONE" "$O/logs/quick.log" || stop "the quick pass: $(why "$O/logs/quick.log")"; touch "$O/QUICK"; }
echo "$(date '+%F %T') quick pass done"
# no new network later than 10 minutes before the end; stopped for good 3 minutes before it
S409_LIMIT=$(left 600) timeout "$(left 180)" python "$H/layers409.py" run --adni "$A" --out "$O" > "$O/logs/run.log" 2>&1; code=$?
grep -q "STOP: " "$O/logs/run.log" && stop "$(why "$O/logs/run.log")"
[ $code = 0 ] || [ $code = 124 ] || stop "run: $(why "$O/logs/run.log")"
[ $code = 124 ] && echo "$(date '+%F %T') stopped by the clock"
timeout 150 python "$H/layers409.py" rule --adni "$A" --out "$O" > "$O/logs/rule.log" 2>&1 || stop "rule: $(why "$O/logs/rule.log")"
if [ "$(tail -n 1 "$O/logs/rule.log")" = "RULE DONE" ]; then
    python "$H/recount409.py" --adni "$A" --out "$O" > "$O/logs/recount.log" 2>&1
    [ "$(tail -n 1 "$O/logs/recount.log")" = "RECOUNT AGREES" ] || stop "C6: $(why "$O/logs/recount.log")"
fi
[ "$(cat "$O"/result.* "$O"/gaps.json "$O"/logs/*.log | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
grep -q "^CHECK FAILS" "$O/result.txt" && stop "$(grep -m1 "^CHECK FAILS" "$O/result.txt")"
touch "$O/DONE"
echo "$(date '+%F %T') JOB DONE; $(used) s in all"

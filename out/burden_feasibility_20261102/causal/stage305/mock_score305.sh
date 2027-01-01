#!/bin/bash
# Stage 305: job_score.sh itself in a mock checkout on made-up codes, killed twice while it scores and started again as Run:ai
# does. Its report must equal score305.py's own (test_resume305.py plain), given as the second argument once that is written.
#   bash mock_score305.sh WORK_FOLDER PLAIN.json
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 PLAIN=$2 PY=/home/ng24/miniconda3/envs/monai_env/bin/python T=${OMP_NUM_THREADS:-4}
CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
rm -rf "$W"; C=$W/checkout; mkdir -p "$W/bin" "$C/$D/stage305" "$C/out"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$C/$x"; done
ln -s "$ROOT/out/regional_pilot_20261028" "$C/out/"
for f in "$ROOT/$D"/*.py; do ln -s "$f" "$C/$D/"; done
for s in 90 187 222 251 260 281 288; do ln -s "$CAUSAL/stage$s" "$C/$D/stage$s"; done
cp "$HERE"/{score305,resume_score305}.py "$C/$D/stage305/"
sed "s/NUM_THREADS=16/NUM_THREADS=$T/g" "$HERE/job_score.sh" > "$C/$D/stage305/job_score.sh"
"$PY" "$HERE/test_resume305.py" world "$C/$D" || exit 1
A=$C/$D/adni O=$C/$D/adni/stage305; mkdir -p "$A/logs"
printf '#!/bin/bash\ncase "$1" in -c) exec %s "$@" ;; esac\necho "$(basename "$1") $2" >> %s/calls.txt\nexec %s %s/test_resume305.py driver "$@"\n' "$PY" "$W" "$PY" "$HERE" > "$W/bin/python"
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH LOG=$A/logs/score2.log
count() { find "$O/parts" -name '*.pkl' 2> /dev/null | wc -l; }
for until in 3 9 0; do
    setsid bash "$C/$D/stage305/job_score.sh" >> "$LOG" 2>&1 & pid=$!
    while [ "$until" != 0 ] && [ "$(count)" -lt $until ]; do sleep 0.3; kill -0 $pid 2> /dev/null || { echo "ended early"; tail -n 3 "$LOG"; exit 1; }; done
    if [ "$until" = 0 ]; then wait $pid; else kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed with $(count) pieces saved"; fi
done
echo "last start: $(grep -c 'done before' "$O/logs/score.log") pieces from before, $(grep -c 'done now' "$O/logs/score.log") made; calls: $(sort "$W/calls.txt" | uniq -c | tr -s ' \n' ' ')"
tail -n 1 "$LOG"
until [ -s "$PLAIN" ] && ! kill -0 "${PLAIN_PID:-0}" 2> /dev/null; do sleep 1; done
"$PY" -c "import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:])
assert a == b, [k for k in a if a[k] != b.get(k)]
print('MOCK SCORE 305 PASSES: the same report as score305.py alone,', len(json.dumps(a)), 'characters')" "$O/score.json" "$PLAIN"

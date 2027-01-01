#!/bin/bash
# Stage 330: job_score.sh itself in a mock checkout on made-up people, killed while it joins the codes and twice while it reads
# them, and started again as Run:ai does. Its report must equal the in-process one (test_score330.py whole WHOLE.json).
#   bash mock_job330.sh WORK_FOLDER WHOLE.json
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 PLAIN=$2 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
echo 600 > /proc/self/oom_score_adj
C=$W/checkout; mkdir -p "$W/bin" "$C/$D/stage330"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$C/$x"; done
ln -s "$ROOT/out/regional_pilot_20261028" "$C/out/"
for f in "$ROOT/$D"/*.py; do ln -s "$f" "$C/$D/"; done
for s in 90 187 222 251 260 281 288 305 317; do ln -s "$CAUSAL/stage$s" "$C/$D/stage$s"; done
"$PY" "$HERE/test_score330.py" world "$C/$D" || exit 1
S=$C/$D/stage330; cp "$HERE/score330.py" "$S/"
sed -e 's/^threads 16$/threads 2/' -e 's/^threads 4$/threads 1/' "$HERE/job_score.sh" > "$S/job_score.sh"
A=$C/$D/adni O=$C/$D/adni/stage330; mkdir -p "$A/logs"
printf '#!/bin/bash\ncase "$1" in -c) exec %s "$@" ;; esac\nexec %s %s/test_score330.py driver "$@"\n' "$PY" "$PY" "$HERE" > "$W/bin/python"
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH LOG=$A/logs/stage330_score1.log
joins() { find "$O/joined" -name '*_s42.npz' 2> /dev/null | wc -l; }
pieces() { find "$O/parts" -name '*.pkl' 2> /dev/null | wc -l; }
for until in "joins 3" "pieces 3" "pieces 9" end; do
    setsid bash "$S/job_score.sh" 1 >> "$LOG" 2>&1 & pid=$!
    if [ "$until" = end ]; then wait $pid; break; fi
    while [ "$(${until% *})" -lt "${until#* }" ]; do sleep 0.1; kill -0 $pid 2> /dev/null || { echo "ended early"; tail -n 3 "$LOG"; exit 1; }; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed with $(joins) joined codes and $(pieces) reads saved"
done
L=$O/logs/r1
echo "last start: $(cat "$L"/read?.log | grep -c ': kept') reads from before, $(cat "$L"/read?.log | grep -c ': read') made; $(grep '^SCORE' "$L/score.log" | sed 's/.*(/(/')"
tail -n 1 "$LOG"; tail -n 1 "$LOG" | grep -q 'JOB DONE round 1' || exit 1
"$PY" "$HERE/test_score330.py" same "$PLAIN" "$O/score_r1.json" || exit 1
echo "a note on 012_S_3456" >> "$L/more.log"; bash "$S/job_score.sh" 1 >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'holds a subject ID' || exit 1
rm "$L/more.log"; bash "$S/job_score.sh" 2 >> "$LOG" 2>&1; echo "round 2, nothing new trained: $(grep '^SCORE' "$O/logs/r2/score.log" | sed 's/.*(/(/')"
[ -s "$O/score_r2.json" ] && [ -s "$O/score_r1.json" ] || exit 1
sed -i 's/^LEAD/ LEAD/' "$S/score330.py"; bash "$S/job_score.sh" 1 >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'score330.py is not' && echo "MOCK JOB 330 PASSES"

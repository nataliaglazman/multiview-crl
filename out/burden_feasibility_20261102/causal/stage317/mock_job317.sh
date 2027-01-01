#!/bin/bash
# Stage 317: job_plain.sh itself in a mock checkout on made-up people, killed once while it builds the codes and twice while it
# reads them, and started again as Run:ai does. Its report must equal the in-process one (test_plain317.py neither NEITHER.json).
#   bash mock_job317.sh WORK_FOLDER NEITHER.json
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 PLAIN=$2 PY=/home/ng24/miniconda3/envs/monai_env/bin/python
CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
C=$W/checkout; mkdir -p "$W/bin" "$C/$D/stage305" "$C/$D/stage317"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$C/$x"; done
ln -s "$ROOT/out/regional_pilot_20261028" "$C/out/"
for f in "$ROOT/$D"/*.py; do ln -s "$f" "$C/$D/"; done
for s in 90 187 222 251 260 281 288; do ln -s "$CAUSAL/stage$s" "$C/$D/stage$s"; done
sha=$("$PY" "$HERE/test_plain317.py" world "$W/made_up" | tail -n 1) || exit 1
mv "$W/made_up/adni" "$C/$D/adni"; cp "$W/made_up/map.npz" "$C/$D/stage305/geo16.npz"; cp "$CAUSAL/stage305/score305.py" "$C/$D/stage305/"
S=$C/$D/stage317; sed "s/f328bd4c6074/$sha/" "$HERE/plain317.py" > "$S/plain317.py"  # the small map in place of the real one
of() { sha256sum "$1" | cut -c1-12; }
sed -e "s/plain317.py:[0-9a-f]*/plain317.py:$(of "$S/plain317.py")/" -e "s/geo16.npz:[0-9a-f]*/geo16.npz:$(of "$C/$D/stage305/geo16.npz")/" \
    -e 's/^threads 16$/threads 2/' -e 's/^threads 4$/threads 1/' "$HERE/job_plain.sh" > "$S/job_plain.sh"
A=$C/$D/adni O=$C/$D/adni/stage317; mkdir -p "$A/logs"
printf '#!/bin/bash\ncase "$1" in -c) exec %s "$@" ;; esac\necho "$2 ${5:-}" >> %s/calls.txt\nexec %s %s/test_plain317.py driver "$@"\n' "$PY" "$W" "$PY" "$HERE" > "$W/bin/python"
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH LOG=$A/logs/stage317.log
codes() { find "$O/codes" -name '*.npz' 2> /dev/null | wc -l; }
pieces() { find "$O/parts" -name '*.pkl' 2> /dev/null | wc -l; }
for until in "codes 4" "pieces 6" "pieces 30" end; do
    setsid bash "$S/job_plain.sh" >> "$LOG" 2>&1 & pid=$!
    if [ "$until" = end ]; then wait $pid; break; fi
    while [ "$(${until% *})" -lt "${until#* }" ]; do sleep 0.1; kill -0 $pid 2> /dev/null || { echo "ended early"; tail -n 3 "$LOG"; exit 1; }; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed with $(codes) codes and $(pieces) reads saved"
done
echo "last start: $(cat "$O"/logs/read?.log | grep -c ': kept') reads from before, $(cat "$O"/logs/read?.log | grep -c ': read') made; $(grep '^SCORE' "$O/logs/score.log" | sed 's/.*(/(/'); calls: $(sort "$W/calls.txt" | uniq -c | tr -s ' \n' ' ')"
tail -n 1 "$LOG"; tail -n 1 "$LOG" | grep -q 'JOB DONE' || exit 1
"$PY" "$HERE/test_plain317.py" same "$PLAIN" "$O/score.json" || exit 1
echo "a note on 012_S_3456" >> "$O/logs/read0.log.log"; bash "$S/job_plain.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'holds a subject ID' || exit 1
sed -i 's/^FAR/ FAR/' "$S/plain317.py"; bash "$S/job_plain.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'plain317.py is not' && echo "MOCK JOB 317 PASSES"

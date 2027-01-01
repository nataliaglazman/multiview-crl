#!/bin/bash
# Stage 358: job_lists.sh itself in a mock checkout on made-up people, killed once while it finds the lists and twice while it reads, and started again as Run:ai does. Its report
# must equal the in-process one (test_lists358.py wins WINS.json). MOCK_PY: the python to use; MOCK_PATH: more folders for it to import from.
#   bash mock_job358.sh WORK_FOLDER WINS.json
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd) W=$1 PLAIN=$2 PY=${MOCK_PY:-/home/ng24/miniconda3/envs/monai_env/bin/python}
CAUSAL=$(dirname "$HERE") ROOT=$(cd "$HERE/../../../.." && pwd) D=out/burden_feasibility_20261102
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
C=$W/checkout; mkdir -p "$W/bin" "$C/$D/stage305" "$C/$D/stage317" "$C/$D/stage358"
for x in training models data eval utils; do ln -s "$ROOT/$x" "$C/$x"; done
ln -s "$ROOT/out/regional_pilot_20261028" "$C/out/"
for f in "$ROOT/$D"/*.py "$ROOT/$D"/reference; do [ -e "$f" ] && ln -s "$f" "$C/$D/"; done
for s in 187 222 251 260 281 288; do ln -s "$CAUSAL/stage$s" "$C/$D/stage$s"; done
export PYTHONDONTWRITEBYTECODE=1
sha=$(PYTHONPATH=${MOCK_PATH:-} "$PY" "$HERE/test_lists358.py" world "$W/made_up" | tail -n 1) || exit 1
mv "$W/made_up/adni" "$C/$D/adni"; cp "$W/made_up/map.npz" "$C/$D/stage305/geo16.npz"; cp "$CAUSAL/stage305/score305.py" "$C/$D/stage305/"
for f in stage105/anchors.csv stage138/freesurfer.csv bank_n4_64/manifest.csv; do mkdir -p "$(dirname "$C/$D/adni/$f")"; echo "made up" > "$C/$D/adni/$f"; done
sed "s/f328bd4c6074/$sha/" "$CAUSAL/stage317/plain317.py" > "$C/$D/stage317/plain317.py"  # the small map in place of the real one
S=$C/$D/stage358; cp "$HERE/lists358.py" "$CAUSAL/stage342/depth342.py" "$S/"
of() { sha256sum "$1" | cut -c1-12; }
cp "$HERE/job_lists.sh" "$S/job_lists.sh"
grep -oE '(stage|adni/)[^ :]*:[0-9a-zA-Z]{12}' "$HERE/job_lists.sh" | while IFS=: read -r f old; do  # the made-up files' checksums; every shared script keeps the real one
    real=${f//'${E}'/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly}
    case "$f" in adni/*|stage305/geo16.npz|stage317/plain317.py) sed -i "s/$old/$(of "$C/$D/$real")/" "$S/job_lists.sh" ;; esac
done
sed -i -e 's/^threads 16$/threads 2/' -e 's/^threads 4$/threads 1/' "$S/job_lists.sh"
A=$C/$D/adni O=$C/$D/adni/stage358; mkdir -p "$A/logs"
printf '#!/bin/bash\nexport PYTHONPATH=%s:$PYTHONPATH\ncase "$1" in -c) exec %s "$@" ;; esac\necho "$2 ${5:-}" >> %s/calls.txt\nexec %s %s/test_lists358.py driver "$@"\n' "${MOCK_PATH:-}" "$PY" "$W" "$PY" "$HERE" > "$W/bin/python"
chmod +x "$W/bin/python"; export PATH=$W/bin:$PATH LOG=$A/logs/stage358.log
regions() { cat "$O"/logs/build_*.log 2> /dev/null | grep -c '^region'; }
pieces() { find "$O/parts" -name '*.pkl' 2> /dev/null | wc -l; }
for until in "regions 3" "pieces 6" "pieces 30" end; do
    setsid bash "$S/job_lists.sh" >> "$LOG" 2>&1 & pid=$!
    if [ "$until" = end ]; then wait $pid; break; fi
    while [ "$(${until% *})" -lt "${until#* }" ]; do sleep 0.2; kill -0 $pid 2> /dev/null || { echo "ended early"; tail -n 3 "$LOG"; exit 1; }; done
    kill -9 -- "-$pid"; wait $pid 2> /dev/null; echo "killed with $(regions) regions and $(pieces) reads done"
done
echo "last start: $(cat "$O"/logs/read?.log | grep -c ': kept') reads from before, $(cat "$O"/logs/read?.log | grep -c ': read') made; $(grep '^SCORE' "$O/logs/score.log" | sed 's/.*(/(/'); calls: $(sort "$W/calls.txt" | uniq -c | tr -s ' \n' ' ')"
tail -n 1 "$LOG"; tail -n 1 "$LOG" | grep -q 'JOB DONE' || exit 1
PYTHONPATH=${MOCK_PATH:-} "$PY" "$HERE/test_lists358.py" same "$PLAIN" "$O/score.json" || exit 1
echo "a note on 012_S_3456" >> "$O/logs/read0.log.log"; bash "$S/job_lists.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'holds a subject ID' || exit 1
echo "# changed" >> "$S/depth342.py"; bash "$S/job_lists.sh" >> "$LOG" 2>&1; tail -n 1 "$LOG" | cut -c21-
tail -n 1 "$LOG" | grep -q 'depth342.py is not' && echo "MOCK JOB 358 PASSES: lists358.py $(of "$HERE/lists358.py"), job_lists.sh $(of "$HERE/job_lists.sh")"

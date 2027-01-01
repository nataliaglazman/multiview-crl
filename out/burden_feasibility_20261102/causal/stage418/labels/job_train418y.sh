#!/bin/bash
# Stage 418, yardstick 3 (rules: RULES_Y.md) inside one Run:ai V100: the usual two encoders trained with labels.   bash out/burden_feasibility_20261102/stage418y/job_train418y.sh
# Saved every 1,250 steps (a pod that starts again goes on from there). At most 45 minutes of a graphics card over all its starts. Always exits 0; the last line says how it ended. S418_* shorten a test; no job sets them.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102
A=$D/adni H=$D/stage418y O=$D/adni/stage418y
STEPS=${S418_STEPS:-10000} EVERY=${S418_EVERY:-1250} LIMIT=${S418_LIMIT:-2700}
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
(cd "$H" && sha256sum -c --quiet frozen_y.sha256) || stop "a frozen file changed"
for pair in stage333/whole333.py:6d8974e37ec5 stage305/region305.py:502d51356a57 stage301/warm.py:74919e5963e4 stage301/run_resumable.sh:66e1cef73170 stage301/resume301.py:da1d4f253b04 stage228/warm.py:9a37181e57fe stage228/export228.py:e39d2e2c8bc3; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONWARNINGS=ignore
export PYTHONPATH=$H:$D/stage301:$D/stage305:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O/logs"
echo "$(date '+%F %T') START stage 418, yardstick 3, on $(hostname); gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | head -n 1)"
[ -e "$O/DONE" ] && { echo "$(date '+%F %T') JOB DONE (done before this start)"; exit 0; }
used=$(cat "$O/seconds" 2> /dev/null || echo 0); used=${used:-0}
(while sleep 10; do echo $((used + SECONDS)) > "$O/seconds.new" && mv "$O/seconds.new" "$O/seconds"; done) & clock=$!
trap 'kill $clock 2> /dev/null' EXIT
[ $((LIMIT - used)) -gt 60 ] || stop "its $LIMIT s of graphics card are used up"
timeout $((LIMIT - used)) python "$H/labels418.py" train "$O" --adni "$A" --steps "$STEPS" --every "$EVERY" >> "$O/logs/train.log" 2>&1 || stop "training: $(tail -n 1 "$O/logs/train.log" | cut -c1-200)"
grep -q "^LABELS DONE" "$O/logs/train.log" || stop "no end of the training"
[ "$(grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' "$O/logs/train.log" "$O/history.json" | awk -F: '{s += $2} END {print s}')" = 0 ] || stop "the logs hold a subject ID"
grep '^{' "$O/logs/train.log"
echo $((used + SECONDS)) > "$O/DONE"
echo "$(date '+%F %T') JOB DONE, $((used + SECONDS)) s of graphics card in all"

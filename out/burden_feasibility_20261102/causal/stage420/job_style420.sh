#!/bin/bash
# Stage 420 (rules: causal/stage420/NOTES.md), the GPU job without training: codes of changed scans, eighteen networks. At most 900 s of a graphics card over all its starts.
# Always exits 0 (a non-zero exit makes Run:ai start the pod again); the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni O=$D/adni/stage420 H=$D/stage420
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
for pair in stage420/NOTES.md:6dfdabd8c3e0 stage420/warm.py:554f7c5bbcae stage420/style420.py:d836fdfe36e7 stage384/export384.py:45f8d9f841ec adni/stage384/ids.npy:4536ed32a42e; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
for m in own_s42 own_s1 own_s2 auto_s42 auto_s1 auto_s2; do [ -e "$O/DONE_$m" ] || stop "the training $m is not done"; done
mkdir -p "$O/logs"; export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONPATH=$H:$D/stage384:$D/stage90:$D:out/regional_pilot_20261028/shim:.
echo "$(date '+%F %T') START stage 420 changed scans on $(hostname); gpu $(nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -n 1)"
if ! grep -q "^STYLE COMPLETE" "$O/logs/style.log" 2> /dev/null; then
    python "$H/style420.py" --adni "$A" --out "$O" --limit "${S420_STYLE_LIMIT:-900}" > "$O/logs/style.log" 2>&1
    tail -n 1 "$O/logs/style.log" | grep -q "^STYLE COMPLETE" || stop "style: $(tail -n 1 "$O/logs/style.log" | cut -c1-250)"
fi
n=$(cat "$O/style_report.json" "$O/logs/style.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}' || true); [ "$n" = 0 ] || stop "the outputs hold a subject ID ($n lines)"
echo "$(date '+%F %T') JOB DONE changed scans; $(grep 'gates pass' "$O/logs/style.log" | cut -c1-200)"

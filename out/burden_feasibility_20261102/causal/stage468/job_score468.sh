#!/bin/bash
# Stage 468 (rules: causal/stage468/NOTES.md), the scoring, processor only. Written by make_score_job468.py. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; H=$D/stage468 A=$D/adni O=$D/adni/stage468
stop() { echo "$(date '+%F %T') JOB FAILED: $*"; exit 0; }
check() { [ "$(sha256sum "$1" 2> /dev/null | cut -c1-12)" = "$2" ] || stop "$1 is not the checked $2"; }
check $D/stage418own/own418.py faefe0300d09
check $D/stage384/read384.py 1a04d9eb9c43
check $D/stage409b/layers409.py bcf613529532
check $D/stage260/score260.py 1b4d75bfdf3e
check $D/stage304/quick/bias304.py cc98d4b877ca
check $D/stage187/code_to_code.py 161ddf192cb7
check $D/stage187/adni_audit.py c9dd99300fd3
check $D/stage371/all371.py 0f692bf4f4da
check $D/stage371/measures371.json fc3a1a5683bf
check $A/stage384/ids.npy 4536ed32a42e
check $A/stage418five/local/people.npz ed14c1d7d228
check $A/stage418five/local/own.npz a56133dc16d5
check $H/NOTES.md b27b2ca59e48
check $H/score468.py ed85b7d9e185
check $D/stage420/read420.py fe8cf463afd5
check $D/stage418u/levels_real418.py 5dd291c00d8e
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=100000000000 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$H:$D/stage418own:$D/stage418u:$D/stage420:$D/stage415:$D/stage409b:$D/stage406:$D/stage400:$D/stage384:$D/stage376:$D/stage371:$D/stage375:$D/stage344:$D/stage339:$D/stage328:$D/stage331:$D/stage323:$D/stage318:$D/stage317:$D/stage305:$D/stage304/quick:$D/stage281:$D/stage260:$D/stage251:$D/stage187:$D/stage208:$D/stage90:$D/stage355:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage410:$D:out/regional_pilot_20261028/shim:.:$A/stage115/vendor
[ -n "${S468_COUNT:-}" ] || { [ -e "$O/DONE_S" ] && [ -e "$O/DONE_R" ]; } || stop "a training is not done"
mkdir -p "$O/score" "$O/logs"
echo "$(date '+%F %T') START scoring on $(hostname)"
python "$H/score468.py" "$A" "$O/score" --jobs "${JOBS:-14}" > "$O/logs/score.log" 2>&1
tail -n 1 "$O/logs/score.log" | grep -q "^SCORE DONE" || stop "$(tail -n 1 "$O/logs/score.log" | cut -c1-250)"
[ "$(cat "$O/score/result.json" "$O/score/rule.txt" "$O/logs/score.log" | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output names a person"
echo "$(date '+%F %T') JOB DONE scoring"

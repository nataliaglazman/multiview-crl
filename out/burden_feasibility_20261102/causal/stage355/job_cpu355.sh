#!/bin/bash
# Stage 355, the pilot's two CPU jobs (rules: causal/stage355/NOTES.md), nothing trained.   bash out/burden_feasibility_20261102/stage355/job_cpu355.sh banks|score
# banks: the 2 mm scans with spots, for every number of spots that passed the check and for the largest one at 4 times the contrast; and the networks that never saw a spot, read.
# score: the gates and the pick, then the second program. Always exits 0; the last line says how it ended.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 0
D=out/burden_feasibility_20261102; A=$D/adni H=$D/stage355 O=$D/adni/stage355
stop() { echo "$(date '+%F %T') CPU JOB FAILED: $*"; exit 0; }
WHAT=${1:-}
case "$WHAT" in banks | score) ;; *) stop "no such job: $WHAT" ;; esac
for pair in stage355/pilot355.py:2d7a858535a8 stage355/next355.py:36f532ef7bf4 stage355/spots355.py:c69f6529f12f stage355/recount_pilot355.py:d93b347e64bd stage345/score345.py:50ed14697e87 stage345/recount345.py:8aac0f8b58df \
    stage343/spots343.py:88c5921f8e9f stage340/spot340.py:3c23bb5a72d7 stage340/again340.py:f8fbf1dfc454 stage330/window330.py:4ae52d88c660 stage305/score305.py:2eef42049537 \
    stage281/core281.py:f670bf5e227f stage260/score260.py:1b4d75bfdf3e stage187/code_to_code.py:161ddf192cb7; do
    [ "$(sha256sum "$D/${pair%%:*}" 2> /dev/null | cut -c1-12)" = "${pair##*:}" ] || stop "${pair%%:*} is not ${pair##*:}"
done
T=${S355_THREADS:-16}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T MKL_NUM_THREADS=$T
export PYTHONPATH=$H:$D/stage345:$D/stage343:$D/stage340:$D/stage330:$D/stage317:$D/stage305:$D/stage281:$D/stage260:$D/stage222:$D/stage251:$D/stage187:$D/stage288:$D/stage90:$D:out/regional_pilot_20261028/shim:.
mkdir -p "$O"/{logs,parts,lows}
echo "$(date '+%F %T') START stage 355, $WHAT, on $(hostname)"
[ -e "$O/DONE_$WHAT" ] && { echo "$(date '+%F %T') CPU JOB DONE $WHAT (done before this start)"; exit 0; }
if [ "$WHAT" = banks ]; then
    pass=$(python -c "import json, sys; print(*json.load(open(sys.argv[1]))['pass'])" "$O/read.json") || stop "the check has no result"
    [ -n "$pass" ] || stop "no number of spots passed the check"
    bank() {  # SPOTS TIMES NAME
        [ -s "$O/bank_spots$3/bank_meta.json" ] && return
        python "$H/spots355.py" bank "$O/bank_spots$3" --adni "$A" --place "$O/place.json" --draw "$O/draw" --spots "$1" --times "$2" --reads "$O/read.json" > "$O/logs/bank_$3.log" 2>&1 \
            || stop "bank $3: $(tail -n 1 "$O/logs/bank_$3.log" | cut -c1-200)"
        grep '^BANK ' "$O/logs/bank_$3.log"
    }
    for k in $pass; do bank "$k" 1 "$k"; done
    bank "${pass##* }" 4 "${pass##* }x4"
    for t in nospot_S_s42 nospot_S_s1 nospot_S_s2 nospot_Q_s42 nospot_Q_s1 nospot_Q_s2; do
        [ -e "$O/parts/$t.npz" ] && continue
        python "$H/pilot355.py" read "$O/parts/$t.tmp.npz" "$t" --adni "$A" > "$O/logs/read_$t.log" 2>&1 || stop "$t: $(tail -n 1 "$O/logs/read_$t.log" | cut -c1-200)"
        mv "$O/parts/$t.tmp.npz" "$O/parts/$t.npz"
        tail -n 1 "$O/logs/read_$t.log"
    done
    python - "$O/parts" <<'P' || stop "a network that never saw a spot reads more than .05"
import glob, sys
import numpy as np
sys.exit(max(float(np.load(f)["r"][-1, :, 0].max()) for f in glob.glob(sys.argv[1] + "/nospot_*.npz")) > 0.05)
P
else
    [ "$(python "$H/next355.py" "$A" 2>&1)" = END ] || stop "runs are missing"
    python "$H/pilot355.py" rule "$O/pilot.json" --adni "$A" > "$O/pilot.txt" 2> "$O/logs/rule.log" || stop "rule: $(tail -n 1 "$O/logs/rule.log" | cut -c1-200)"
    grep -q '^NOTHING IS READ' "$O/pilot.txt" && { cat "$O/pilot.txt"; stop "a gate does not pass"; }
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python "$H/recount_pilot355.py" "$O/pilot.json" --adni "$A" --procs $((T / 2 > 0 ? T / 2 : 1)) > "$O/logs/recount_pilot.log" 2>&1
    grep -qx 'RECOUNT AGREES' "$O/logs/recount_pilot.log" || stop "the recount disagrees: $(tail -n 3 "$O/logs/recount_pilot.log" | tr '\n' ' ' | cut -c1-300)"
fi
[ "$(cat "$O"/*.json "$O"/*.txt "$O"/logs/*.log 2> /dev/null | grep -a -c -E '[0-9]{3}_S_[0-9]{3,5}')" = 0 ] || stop "an output holds a subject ID"
touch "$O/DONE_$WHAT"
echo "$(date '+%F %T') CPU JOB DONE $WHAT"

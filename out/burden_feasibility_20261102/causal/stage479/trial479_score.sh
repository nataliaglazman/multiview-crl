#!/bin/bash
# Stage 479's scoring job itself on made-up people, in a made-up checkout as stage 463's rehearsal made it.   bash trial479_score.sh WORK WORLD [JOBS]       WORK: a new folder
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd) C=$(cd "$(dirname "$0")/.." && pwd) W=$1 WORLD=$2 D=out/burden_feasibility_20261102; export JOBS=${3:-3}
[ ! -e "$W" ] || { echo "$W exists"; exit 1; }
HERE=$S; . "$C/stage463/env463.sh"; echo 600 > /proc/self/oom_score_adj
M=$W/checkout; R=$M/$D; mkdir -p "$W/bin"; cp -rs /data/natalia/stage406_trial/read/checkout "$M" || exit 1
rm -rf "$R/adni" "$R/stage425" "$R/stage431c" "$R/stage479"; mkdir -p "$R"/adni/{stage425,stage460} "$R/stage431c" "$R/stage479" "$R/adni/stage479"; ln -s "$C/stage425" "$R/stage425"
for f in stage371/all371.py stage304/quick/bias304.py stage384/export384.py; do mkdir -p "$R/$(dirname $f)"; cp --remove-destination "$C/$f" "$R/$f"; done
cp "$C/stage431/third/score431.py" "$R/stage431c/"; cp "$S"/{RULES.md,words479.py,netlist.py,score479.py,score463.py,recount463.py,recount479.py,change479.py,answer479.py,job_score479.sh,shared479.sha256} "$R/stage479/"
printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > "$W/bin/python"; chmod +x "$W/bin/python"
A=$R/adni O=$R/adni/stage479 J=$R/stage479/job_score479.sh
export S425_STUDIES=3
(cd "$S" && "$PY" world479.py "$A" "$O" "$WORLD") | tail -n 1
(cd "$A" && sha256sum stage460/{codes,parts}/*.npz stage460/bias/*.npz stage425/people.npz) > "$R/stage479/inputs479.sha256"
seal() { (cd "$R/stage479" && sha256sum RULES.md *.py job_score479.sh inputs479.sha256 shared479.sha256 > frozen.sha256); }; seal
job() { (unset PYTHONPATH; export PATH=$W/bin:$PATH S479_TRIAL=1 S479_SIDE=$JOBS; bash "$J" 2>&1 | cut -c1-330); }
SECONDS=0; job; echo "$SECONDS s"; head -n 40 "$O/answer.txt" | cut -c1-220; tail -n 3 "$O/logs/recount.log" "$O/logs/recount_changes.log" "$O/logs/recount_bias.log" | cut -c1-260; head -n 3 "$O/bias.txt" | cut -c1-200
echo "TRIAL DONE $WORLD"

#!/bin/bash
# Stage 335 from the scans to the answer on this PC. ONLY after the user's yes: their words stand in word.txt, or nothing starts.
#   setsid nohup bash -c "$(cat causal/stage335/start335.sh)" start335.sh [PID] >> causal/stage335/logs/start.log 2>&1 &
# Builds the bare scans on the fast disk and keeps a copy on /data, cuts region g01, reads the gate, waits until process PID (stage 326's
# whole-brain runs) has ended, trains the ten runs (long335.sh) and reads the rules (read335.py). A step that is done is not done again.
set -euo pipefail
cd /home/ng24/projects/multiview-crl
D=out/burden_feasibility_20261102 S=$PWD/out/burden_feasibility_20261102/causal/stage335
FAST=${FAST:?name the folder on the fast disk} KEEP=/data/natalia/synthetic_banks/stage335 B=bank_causal_nofield_fixedpos_s335b
PY=$HOME/miniconda3/envs/monai_env/bin/python
[ "$(tr -d '[:space:]' < $S/word.txt 2> /dev/null | wc -c)" -ge 20 ] || { echo "the user's words are not in $S/word.txt: nothing starts"; exit 1; }
export PYTHONPATH=$PWD/$D:$PWD/out/regional_pilot_20261028/shim:$PWD PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p $S/logs $KEEP
echo 800 > /proc/self/oom_score_adj
if [ ! -e $FAST/$B/bank335.json ]; then
    [ ! -e $FAST/$B ] || { echo "$FAST/$B is half written: look at it first"; exit 1; }
    [ "$(df --output=avail -B1G "$FAST" | tail -n 1 | tr -d ' ')" -ge 12 ] && [ "$(df --output=avail -B1G /data | tail -n 1 | tr -d ' ')" -ge 12 ] || { echo "less than 12 GB free"; exit 1; }
    "$PY" $S/build335.py $FAST/$B --workers 4 > $S/logs/build.log 2>&1
fi
echo "$(date '+%F %T') scans built"
"$PY" $S/gates335.py $FAST/$B
rsync -a -S $FAST/$B $FAST/${B}_g01 $KEEP/
for b in $B ${B}_g01; do [ -e $D/$b ] || ln -s $FAST/$b $D/$b; done
echo "$(date '+%F %T') the gate passes; waiting for the card"
[ -z "${1:-}" ] || while kill -0 "$1" 2> /dev/null; do sleep 60; done
bash $S/long335.sh test s335b
"$PY" $S/read335.py > $S/logs/read.log 2>&1
echo "$(date '+%F %T') STAGE 335 READ"
cut -c1-240 $S/run/read.txt

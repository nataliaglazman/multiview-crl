#!/bin/bash
# Stage 249: wait for gate G1's process (PID $1) to end, then start the calibration only if G1 and G2 passed.
cd /home/ng24/projects/multiview-crl
S=out/burden_feasibility_20261102/causal/stage249
while kill -0 "$1" 2>/dev/null; do sleep 20; done
if /home/ng24/miniconda3/envs/monai_env/bin/python -c "import json,sys; g=json.load(open('$S/gates.json')); sys.exit(0 if g.get('G1 full',{}).get('pass') and g['G2']['pass'] else 1)"; then
  WORKERS=${WORKERS:-6} bash $S/run_noise249.sh calib > $S/sim/calib.log 2>&1
  echo "calibration exit $?" >> $S/sim/calib.log
else
  echo "$(date '+%F %T') G1 or G2 failed (see gates.json); calibration not started" > $S/sim/calib.log
fi

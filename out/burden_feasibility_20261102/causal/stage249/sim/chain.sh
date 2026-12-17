#!/bin/bash
# Stage 249 after the calibration: margin and power draws, the reading's numbers, then the described draws.
cd /home/ng24/projects/multiview-crl
S=out/burden_feasibility_20261102/causal/stage249
export WORKERS=${WORKERS:-8}
bash $S/run_noise249.sh margin && bash $S/run_noise249.sh rules && bash $S/run_noise249.sh described
echo "chain exit $?"

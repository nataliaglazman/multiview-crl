#!/bin/bash
# Stage 439: the long preparation, detached. Log on /data.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore TMPDIR=/data/natalia/stage439/tmp
P=$HOME/miniconda3/envs/monai_env/bin/python
nice -n 5 $P prep439.py run main --workers 3 && nice -n 5 $P prep439.py run more --workers 3

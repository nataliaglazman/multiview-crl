#!/bin/bash
# Stage 426: the rest of gate G1 once the training-job rehearsal has ended, one run at a time, each waiting for 8 GB of free memory.
cd "$(dirname "$0")" || exit 1
until grep -q "MOCK 426 END" mock.log; do sleep 20; done
ROOM=8 GO_ON=1 S426_MOVES=2 THREADS=6 CUDA_VISIBLE_DEVICES= bash check_trainer426.sh /data/natalia/stage426_trial g05 8 > trainer.log 2>&1

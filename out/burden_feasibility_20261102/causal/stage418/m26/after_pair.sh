#!/bin/bash
# When the corrected pair has ended: codes and reading; then sets; then the moved-scan reading.
cd "$(dirname "$0")/.." || exit 1
until ! pgrep -f "run26b.sh (own|other) 6" > /dev/null; do sleep 5; done
cat m26/train_o*2.log | cut -c1-250
bash m26/py26.sh $PWD/m26/codes26b.py > m26/codes26b_2.log 2>&1 || { tail -n 3 m26/codes26b_2.log; exit 1; }
OMP_NUM_THREADS=1 bash m26/py26.sh $PWD/m26/score26b.py read > m26/read_pair.log 2>&1
sed -n '/^M-own/,$p' m26/read_pair.log

#!/bin/bash
# attempt N was ended by the PC running out of memory at 09:21; it goes on where it stopped, with 3 workers, once the bias reading has ended and 8 GB are free
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "bias26/bias26.py 3" > /dev/null || [ "$(free -g | awk 'NR==2{print $7}')" -lt 8 ]; do sleep 20; done
echo 600 > /proc/self/oom_score_adj
exec bash simn/run_n3.sh

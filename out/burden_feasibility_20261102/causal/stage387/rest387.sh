#!/bin/bash
# When ALL-11_stripes is read (check 1): end run387.py and train the other four settings, two side by side, until 10:06 GMT at the latest (60 minutes after the start at 09:06:15).
cd "$(dirname "$0")"; P=/home/ng24/miniconda3/envs/monai_env/bin/python; export PYTHONDONTWRITEBYTECODE=1
until grep -q "^READ ALL-11_stripes" train.log; do sleep .5; done
pkill -INT -f "python run387.py train"; sleep 2; pkill -KILL -f "python run387.py train"; sleep 1
rm -rf /data/natalia/synthetic_banks/stage387/FOUR-11_disc   # at most a few seconds old, nothing saved in it yet
end=$(date -u -d "2026-12-28 10:06:10" +%s)
for f in disc stripes; do timeout -s INT $((end - $(date +%s))) $P rest387.py FOUR-11_$f FOUR-7_$f > rest_$f.log 2>&1 & done
wait; echo "ended $(date -u)" > rest_end.txt

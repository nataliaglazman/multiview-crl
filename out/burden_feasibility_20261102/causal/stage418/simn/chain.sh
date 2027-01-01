#!/bin/bash
# Attempt N: waits for both rebuilt sets of scans, then makes their added numbers.
H=$(cd "$(dirname "$0")/../sim" && pwd); . "$H/env.sh"; cd causal/stage418 || exit 1
for b in s283l:build_l s279s1:build_s1; do
    until tail -n 1 "simn/${b#*:}.log" 2> /dev/null | grep -q "BANK DONE"; do sleep 10; done
    OMP_NUM_THREADS=6 nice $PY simn/simn418.py detail "${b%%:*}" > "simn/detail_${b%%:*}.log" 2>&1
done
echo CHAIN DONE > simn/chain.done

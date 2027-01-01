#!/bin/bash
cd "$(dirname "$0")"; sha256sum -c --quiet frozen2.sha256 || { echo STOPPED; exit 1; }
echo 600 > /proc/self/oom_score_adj; renice -n 10 $$ > /dev/null
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
H=$(head -1 out/rows1.csv | tr -d '\r')
go() { # name factor groups...: a file of its own, starting with the rows read before
    local f=out/w_$1.csv; { echo "$H"; grep -E "^(ALL-11|untrained|rebuild),$2," out/rows1.csv | tr -d '\r'; } > $f
    ONLY=$2 $PY inside387.py run $f ${@:3} > w_$1.log 2>&1 || echo "STOPPED $1"; }
join() { { echo "$H"; tail -qn +2 out/rows1.csv out/w_*.csv | tr -d '\r' | sort -u | sort -t, -k1,1 -k2,2 -k3,3n; } > out/networks.csv; }
go s1 stripes ALL-11 & go s2 stripes rebuild & go d2 disc rebuild & go s3 stripes untrained & wait
join; $PY inside387.py result out/networks.csv > out/result_first.txt; echo "$(date +%T) FIRST DONE"
go f1 disc FOUR-11 & go f2 stripes FOUR-11 & go f3 disc FOUR-7 & go f4 stripes FOUR-7 & wait
join; $PY inside387.py result out/networks.csv > out/result.txt; echo "$(date +%T) ALL DONE"

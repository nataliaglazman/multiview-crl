#!/bin/bash
# part U after the readings of copies 7 and 8: pack, send the studies, graphs here
cd "$(dirname "$0")" || exit 1
until [ -s ../m31/read31a_7.txt ] && [ -s ../m31/read31a_8.txt ]; do sleep 20; done
bash ../m26/py26.sh "$PWD/study_U.py" pack "$PWD/U_pack1.npz" || exit 1
bash go_study.sh U_pack1.npz 1 3 > watch_study1.log 2>&1 < /dev/null &
until [ "$(free -m | awk '/^Mem/{print $7}')" -gt 14000 ]; do sleep 20; done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 bash ../m26/py26.sh "$PWD/study_U.py" graph "$PWD/U_pack1.npz" 4
wait
bash ../m26/py26.sh "$PWD/study_U.py" result "$PWD/U_pack1.npz" "$PWD/U_runs"
echo "U ENDED"

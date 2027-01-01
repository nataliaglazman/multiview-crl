#!/bin/bash
H=$(cd "$(dirname "$0")/.." && pwd); . "$H/sim/env.sh"; cd "$H" || exit 1
(cd simb && sha256sum -c --quiet frozen_sb.sha256) || exit 1
nice $PY simb/simb418.py numbers main faint strong || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice $PY simb/simb418.py read 5 && $PY simb/simb418.py answer && echo ALL DONE

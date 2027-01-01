#!/bin/bash
# Stage 413: the codes of finished runs, then the reading.   bash score413.sh new:512:6 old:512:6
. "$(dirname "$0")/../stage398/env398.sh"; T=2; export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
nice -n 5 $PY $D/causal/stage413/score413.py codes "$@" && nice -n 5 $PY $D/causal/stage413/score413.py read

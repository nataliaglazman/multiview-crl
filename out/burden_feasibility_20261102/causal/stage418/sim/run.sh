#!/bin/bash
# Stage 418, attempt F (RULES_F.md): reads the three sets one after another, then the bias.
cd "$(dirname "$0")" && sha256sum -c --quiet frozen_f.sha256 || { echo "not the frozen files"; exit 1; }
H=$PWD; . ./env.sh
for s in 1 2 3; do nice -n 5 $PY $H/sim418.py read $s || exit 1; done
nice -n 5 $PY $H/sim418.py answer; date -u
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 $PY $H/sim418.py bias 5 && nice -n 5 $PY $H/sim418.py answer; date -u; echo "ATTEMPT F DONE"

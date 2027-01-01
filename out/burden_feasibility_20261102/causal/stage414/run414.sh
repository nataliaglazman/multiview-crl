#!/bin/bash
# Stage 414 (RULES.md): build the three sets, then read each; stops at the first failed check.
cd "$(dirname "$0")" && sha256sum -c --quiet frozen.sha256 || { echo "not the frozen files"; exit 1; }
. ./env414.sh; H=causal/stage414
for s in 1 2 3; do OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 12 $PY $H/made414.py build $s 6 || exit 1; done
for s in 1 2 3; do nice -n 12 $PY $H/clean414.py set $s || exit 1; done
nice -n 12 $PY $H/clean414.py answer; date -u

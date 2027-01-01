#!/bin/bash
cd "$(dirname "$0")" || exit 1; export OMP_NUM_THREADS=2 TMPDIR=/data/natalia/stage413_fresh/tmp
for k in other s7; do for w in codes read; do bash ../stage418/m26/py26.sh $PWD/strong34x.py $w $k || echo FAILED; done; done
OMP_NUM_THREADS=3 bash ../stage418/m26/py26.sh $PWD/other/check34o.py /data/natalia/stage413_fresh/runs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_rebuildother4131e3still_nb1999_codebatch_predict0_c128_40k_s6 2000
OMP_NUM_THREADS=3 bash ../stage418/m26/py26.sh $PWD/other/plain34o.py plain
echo LAST READ

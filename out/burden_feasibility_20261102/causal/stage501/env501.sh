# source it: Python and folders for stage 501 (lab PC, processors only, 5 processes of one thread)
. /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage481/env481.sh
export PYTHONPATH=$PYTHONPATH:$C/stage484:$C/stage486
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_MMAP_THRESHOLD_=4294967296 MALLOC_TRIM_THRESHOLD_=4294967296 MALLOC_TOP_PAD_=268435456   # keeps freed memory; without it half of the time went into asking for it again
JOBS=5

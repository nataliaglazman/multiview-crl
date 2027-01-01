# source it: Python and folders for the lab PC's tests of stage 503
source /home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage481/env481.sh
export PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd):$C/stage418/l9:$PYTHONPATH OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

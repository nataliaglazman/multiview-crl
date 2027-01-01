cd /data/natalia/stage418_trial/checkout; D=out/burden_feasibility_20261102 A=$PWD/$D/adni H=$D/stage418d
P=$(eval echo "$(grep '^export PYTHONPATH' $D/stage418d/job418d.sh | sed 's/export PYTHONPATH=//')")
export PYTHONPATH=$P OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
time /home/ng24/miniconda3/envs/monai_env/bin/python - <<'P'
import sys, inspect
sys.path.insert(0,"out/burden_feasibility_20261102/stage418d")
import mock418d as X, all371, both304 as B, world384r as M
from pathlib import Path
print(all371.__file__, inspect.getsource(all371.score_cmd)[:300])
B.table=M.table
import multiprocessing
a=Path("out/burden_feasibility_20261102/adni")
with multiprocessing.get_context("fork").Pool(8) as p: p.map(X.one,[(k,i,a) for k in ("Se","Qe") for i in range(18)],chunksize=1)
P
ls $D/adni/stage371/parts | grep Se

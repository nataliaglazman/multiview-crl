# the PC's paths for the rehearsal, as the job's on the cluster
C=/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal; D0=${C%/causal}
PY=/home/ng24/miniconda3/envs/monai_env/bin/python
STUDY=$C/stage445:$C/stage355:$C/stage345:$C/stage343:$C/stage340:$C/stage330:$C/stage371:$C/stage344:$C/stage339:$C/stage328:$C/stage331:$C/stage323:$C/stage318:$C/stage305:$C/stage304/quick:$C/stage281:$C/stage260:$C/stage251:$C/stage187:$C/stage208:$C/stage371/cluster_code/stage90:$C/stage90:$D0:/home/ng24/projects/multiview-crl/out/regional_pilot_20261028/shim:/home/ng24/projects/multiview-crl
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

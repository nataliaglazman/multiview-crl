cd /home/ng24/projects/multiview-crl; export CUDA_VISIBLE_DEVICES= PYTHONPATH=.:out/regional_pilot_20261028/shim PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; echo 600 > /proc/self/oom_score_adj
date +%T; nice -n 10 /home/ng24/miniconda3/envs/monai_env/bin/python out/burden_feasibility_20261102/causal/stage385/inside/ae_landscapes.py; date +%T; echo ENDED
